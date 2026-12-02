import { Play, RefreshCw, ShieldAlert, ShieldCheck } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  computeBacktestStatisticalDiagnostics,
  DEFAULT_RISK_SETTINGS,
  evaluatePolymarketOdds,
  fitWalkForwardDraftBeta,
  powerDevig,
} from '../ml/evMath';
import { buildTrainingDatasetAndKnowledgeBase } from '../ml/featureEngine';
import { DEFAULT_HYPERPARAMS, DotaMatchNeuralNet } from '../ml/neuralNet';
import { fetchPolymarketBacktestPrices, fetchTi2026Dataset } from '../services/openDotaClient';
import type {
  BettingRiskSettings,
  HeroStat,
  HyperParameters,
  PolymarketHistoricalMapPrice,
  ProMatchRecord,
  ProTeam,
  TrainingSample,
} from '../types/dota';

const ALL_RECENT_POOLED_KEY = '__ALL_RECENT_TIER1_POOLED__';
const TI_2026_OPTION_KEY = 'The International 2026 (Aug 13–23 · Historical Archive)';

interface PolymarketBacktestViewProps {
  matches: ProMatchRecord[];
  samples: TrainingSample[];
  heroes: HeroStat[];
  teams: ProTeam[];
  hyperParams: HyperParameters;
  onSyncLatestMatches: () => Promise<{ matches: ProMatchRecord[]; samples: TrainingSample[] }>;
}

interface TournamentOption {
  leagueName: string;
  maps: ProMatchRecord[];
  firstTime: number;
  lastTime: number;
}

interface OutOfSampleMapPrediction {
  match: ProMatchRecord;
  rawModelRadProb: number;
  draftResidualLogit: number;
  ensembleStd: number;
  ratingUncertainty: number;
}

interface SimulatedLedgerRow {
  matchId: number;
  dateLabel: string;
  matchup: string;
  gameLabel: string;
  rawModelSidePct: number;
  anchoredSidePct: number;
  marketAskCents: number;
  evPct: number;
  epistemicStdPct: number;
  appliedBeta: number | null;
  pickSide: 'Radiant' | 'Dire' | 'Pass';
  pickTeam: string;
  stake: number;
  stakePct: number;
  won: boolean | null;
  pnl: number;
  bankrollAfter: number;
  passReason: string | null;
}

function buildTournamentOptions(matchList: ProMatchRecord[]): TournamentOption[] {
  const byLeague = new Map<string, ProMatchRecord[]>();
  let latestGlobalTime = 0;
  for (const m of matchList) {
    if (m.start_time > latestGlobalTime) latestGlobalTime = m.start_time;
    const name = m.league_name || 'Pro Circuit';
    const arr = byLeague.get(name) ?? [];
    arr.push(m);
    byLeague.set(name, arr);
  }
  const refNowSec = Math.max(latestGlobalTime, Math.floor(Date.now() / 1000));
  const activeCutoffSec = refNowSec - 72 * 3600;
  const stageGapSec = 10 * 86400;
  const options: TournamentOption[] = [];

  for (const [leagueName, maps] of byLeague.entries()) {
    const sorted = [...maps].sort((a, b) => a.start_time - b.start_time);
    const clusters: ProMatchRecord[][] = [];
    for (const m of sorted) {
      const lastCluster = clusters[clusters.length - 1];
      if (
        !lastCluster ||
        m.start_time - lastCluster[lastCluster.length - 1].start_time > stageGapSec
      ) {
        clusters.push([m]);
      } else {
        lastCluster.push(m);
      }
    }
    const isEligible = (c: ProMatchRecord[]) => {
      const lastT = c[c.length - 1]?.start_time ?? 0;
      return c.length >= 6 || (c.length >= 1 && lastT >= activeCutoffSec);
    };
    const eligibleCount = clusters.filter(isEligible).length;
    clusters.forEach((cluster, idx) => {
      if (!isEligible(cluster)) return;
      const isMulti = eligibleCount > 1;
      const label =
        isMulti && idx < clusters.length - 1
          ? `${leagueName} (Qualifiers / Stage ${idx + 1})`
          : isMulti
          ? `${leagueName} (Main Event)`
          : leagueName;
      options.push({
        leagueName: label,
        maps: cluster,
        firstTime: cluster[0]?.start_time ?? 0,
        lastTime: cluster[cluster.length - 1]?.start_time ?? 0,
      });
    });
  }
  return options.sort((a, b) => b.lastTime - a.lastTime);
}

function buildPooledRecentMaps(
  matchList: ProMatchRecord[],
  tournaments: TournamentOption[]
): ProMatchRecord[] {
  if (matchList.length < 100 || tournaments.length === 0) return [];
  const chronological = [...matchList].sort((a, b) => a.start_time - b.start_time);
  const cutoffIdx = Math.min(
    chronological.length - 1,
    Math.max(220, Math.floor(chronological.length * 0.45))
  );
  const minStartSec = chronological[cutoffIdx]?.start_time ?? 0;

  const seen = new Set<number>();
  const pooled: ProMatchRecord[] = [];
  for (const t of tournaments) {
    if (t.leagueName === TI_2026_OPTION_KEY || t.leagueName === ALL_RECENT_POOLED_KEY) continue;
    if (t.firstTime < minStartSec) continue;
    for (const m of t.maps) {
      if (!seen.has(m.match_id)) {
        seen.add(m.match_id);
        pooled.push(m);
      }
    }
  }
  pooled.sort((a, b) => a.start_time - b.start_time);
  // Cap at the latest 220 maps so Polymarket CLOB lookup + daily walk-forward stay responsive
  return pooled.slice(-220);
}

export function PolymarketBacktestView({
  matches,
  samples,
  heroes,
  teams,
  hyperParams,
  onSyncLatestMatches,
}: PolymarketBacktestViewProps) {
  const tournaments = useMemo<TournamentOption[]>(() => {
    const base = buildTournamentOptions(matches);
    const pooledMaps = buildPooledRecentMaps(matches, base);
    const result: TournamentOption[] = [];

    if (pooledMaps.length >= 20) {
      result.push({
        leagueName: ALL_RECENT_POOLED_KEY,
        maps: pooledMaps,
        firstTime: pooledMaps[0]?.start_time ?? 0,
        lastTime: pooledMaps[pooledMaps.length - 1]?.start_time ?? 0,
      });
    }

    result.push(...base);

    const hasTi2026 = base.some((t) => /the international 2026/i.test(t.leagueName));
    if (!hasTi2026) {
      result.push({
        leagueName: TI_2026_OPTION_KEY,
        maps: [],
        firstTime: 1786590206, // 2026-08-13
        lastTime: 1787486918, // 2026-08-23
      });
    }
    return result;
  }, [matches]);

  const defaultLeague = useMemo(() => {
    const pooled = tournaments.find((t) => t.leagueName === ALL_RECENT_POOLED_KEY);
    if (pooled) return pooled.leagueName;
    const blast = tournaments.find((t) => /blast\s*slam/i.test(t.leagueName));
    return blast?.leagueName ?? tournaments[0]?.leagueName ?? '';
  }, [tournaments]);

  const syncedOnOpenRef = useRef(false);
  useEffect(() => {
    if (syncedOnOpenRef.current) return;
    syncedOnOpenRef.current = true;
    onSyncLatestMatches();
  }, [onSyncLatestMatches]);

  const [selectedLeague, setSelectedLeague] = useState<string>('');
  const activeLeague = selectedLeague || defaultLeague;

  const [running, setRunning] = useState(false);
  const [syncingMatches, setSyncingMatches] = useState(false);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Cached out-of-sample predictions & historical CLOB prices for the last run
  const [runLeague, setRunLeague] = useState<string | null>(null);
  const [trainCountUsed, setTrainCountUsed] = useState<number>(0);
  const [calibrationTempUsed, setCalibrationTempUsed] = useState<number>(1.0);
  const [oosPredictions, setOosPredictions] = useState<OutOfSampleMapPrediction[]>([]);
  const [historicalPrices, setHistoricalPrices] = useState<
    Record<number, PolymarketHistoricalMapPrice>
  >({});

  // Interactive bankroll & risk guardrail controls
  const [startingBankroll, setStartingBankroll] = useState<number>(100);
  const [pricingMode, setPricingMode] = useState<'draft-residual' | 'anchored-full'>(
    'draft-residual'
  );
  const [draftBetaMode, setDraftBetaMode] = useState<'auto' | 'manual'>('auto');
  const [manualDraftBeta, setManualDraftBeta] = useState<number>(
    DEFAULT_RISK_SETTINGS.draftResidualBeta
  );
  const [sizingMode, setSizingMode] = useState<
    'quarter-kelly' | 'eighth-kelly' | 'half-kelly' | 'flat-5'
  >('quarter-kelly');
  const [marketAnchorPct, setMarketAnchorPct] = useState<number>(
    Math.round(DEFAULT_RISK_SETTINGS.marketAnchorWeight * 100)
  );
  const [minEvPct, setMinEvPct] = useState<number>(DEFAULT_RISK_SETTINGS.minEvPct);
  const [minPriceCents, setMinPriceCents] = useState<number>(
    Math.round(DEFAULT_RISK_SETTINGS.minSharePrice * 100)
  );
  const [uncertaintyThrottle, setUncertaintyThrottle] = useState<number>(
    DEFAULT_RISK_SETTINGS.uncertaintyThrottle
  );
  const [takerFeePct, setTakerFeePct] = useState<number>(DEFAULT_RISK_SETTINGS.takerFeePct);
  const [spreadCents, setSpreadCents] = useState<number>(1.0);
  const [entryTiming, setEntryTiming] = useState<'post' | 'pre'>('post');
  const [includeGame3ViaSeries, setIncludeGame3ViaSeries] = useState<boolean>(true);

  const activeTournament = useMemo(
    () => tournaments.find((t) => t.leagueName === activeLeague) ?? null,
    [tournaments, activeLeague]
  );

  const handleRunBacktest = async () => {
    if (!activeTournament) return;
    setRunning(true);
    setErrorMsg(null);

    try {
      const isTi2026Archive = activeLeague === TI_2026_OPTION_KEY;
      const isPooledRecent = activeLeague === ALL_RECENT_POOLED_KEY;
      let targetLabel = activeTournament.leagueName;
      let targetMaps: ProMatchRecord[] = [];
      let freshSamples: TrainingSample[] = samples;

      if (isTi2026Archive) {
        targetLabel = 'The International 2026';
        setStatusNote(
          'Fetching all 147 historical TI 2026 maps (league 19719) + strictly pre-TI pro matches from OpenDota...'
        );
        const tiDs = await fetchTi2026Dataset(false);
        if (!tiDs.tiMatches || tiDs.tiMatches.length === 0) {
          throw new Error('No historical matches returned for The International 2026.');
        }

        const teamById = new Map<number, ProTeam>();
        for (const t of teams) teamById.set(t.team_id, t);
        for (const m of tiDs.allMatches) {
          if (!teamById.has(m.radiant_team_id)) {
            teamById.set(m.radiant_team_id, {
              team_id: m.radiant_team_id,
              rating: 1200,
              wins: 0,
              losses: 0,
              last_match_time: m.start_time,
              name: m.radiant_name,
              tag: m.radiant_name.slice(0, 5).toUpperCase(),
              logo_url: null,
            });
          }
          if (!teamById.has(m.dire_team_id)) {
            teamById.set(m.dire_team_id, {
              team_id: m.dire_team_id,
              rating: 1200,
              wins: 0,
              losses: 0,
              last_match_time: m.start_time,
              name: m.dire_name,
              tag: m.dire_name.slice(0, 5).toUpperCase(),
              logo_url: null,
            });
          }
        }

        setStatusNote(
          `Building leak-free chronological Glicko knowledge base across ${tiDs.allMatches.length} pro maps...`
        );
        const built = buildTrainingDatasetAndKnowledgeBase(
          tiDs.allMatches,
          heroes,
          Array.from(teamById.values())
        );
        freshSamples = built.samples;
        targetMaps = tiDs.tiMatches;
      } else {
        setStatusNote('Syncing newly finished pro matches from OpenDota...');
        const fresh = await onSyncLatestMatches();
        const freshTournaments = buildTournamentOptions(fresh.matches);
        freshSamples = fresh.samples.length > 0 ? fresh.samples : samples;

        if (isPooledRecent) {
          targetMaps = buildPooledRecentMaps(fresh.matches, freshTournaments);
          targetLabel = `Pooled Recent Tier-1 Events (${targetMaps.length} maps)`;
        } else {
          const targetTournament =
            freshTournaments.find((t) => t.leagueName === activeLeague) ?? activeTournament;
          targetLabel = targetTournament.leagueName;
          targetMaps = targetTournament.maps;
        }
      }

      const sortedMaps = [...targetMaps].sort((a, b) => a.start_time - b.start_time);
      const firstTime = sortedMaps[0]?.start_time ?? 0;
      const preTournamentSamples = freshSamples.filter((s) => s.start_time < firstTime);
      if (preTournamentSamples.length < 40) {
        throw new Error(
          `Only ${preTournamentSamples.length} matches exist before ${targetLabel}. Load a larger dataset (1000 or 1200 matches) in Ensemble Lab first.`
        );
      }

      const sampleById = new Map(freshSamples.map((s) => [s.match_id, s]));

      // Strictly leak-free chronological walk-forward retraining blocks.
      // Group by UTC day (or 2-day rolling blocks when pooling >16 distinct UTC days).
      const rawDayMap = new Map<string, ProMatchRecord[]>();
      for (const m of sortedMaps) {
        const dayKey = new Date(m.start_time * 1000).toISOString().slice(0, 10);
        const bucket = rawDayMap.get(dayKey) ?? [];
        bucket.push(m);
        rawDayMap.set(dayKey, bucket);
      }
      const rawDays = Array.from(rawDayMap.entries());
      const blockSize = rawDays.length > 16 ? 2 : 1;
      const blocks: Array<{ label: string; maps: ProMatchRecord[] }> = [];
      for (let i = 0; i < rawDays.length; i += blockSize) {
        const slice = rawDays.slice(i, i + blockSize);
        const label =
          slice.length === 1
            ? slice[0][0]
            : `${slice[0][0]}–${slice[slice.length - 1][0].slice(5)}`;
        blocks.push({
          label,
          maps: slice.flatMap(([, list]) => list),
        });
      }

      const preds: OutOfSampleMapPrediction[] = [];
      let lastTrainCount = preTournamentSamples.length;
      let lastCalTemp = 1.0;

      // Use slightly faster walk-forward CV folds (3 folds) for multi-block sweeps while preserving exact ensemble architecture
      const wfHyperParams: HyperParameters = {
        ...DEFAULT_HYPERPARAMS,
        ...hyperParams,
        cvFolds: blocks.length >= 8 ? Math.min(3, hyperParams.cvFolds) : hyperParams.cvFolds,
      };

      for (let bIdx = 0; bIdx < blocks.length; bIdx++) {
        const block = blocks[bIdx];
        const blockStart = Math.min(...block.maps.map((m) => m.start_time));
        const walkForwardTrain = freshSamples.filter((s) => s.start_time < blockStart);

        setStatusNote(
          `Walk-forward refit ${bIdx + 1}/${blocks.length} (${block.label} · ${walkForwardTrain.length} strictly prior maps)...`
        );

        const oosNet = new DotaMatchNeuralNet(undefined, wfHyperParams);
        const summary = await oosNet.trainAsync(walkForwardTrain, wfHyperParams);
        lastTrainCount = summary.productionTrainCount;
        lastCalTemp = summary.calibrationTemp;

        for (const m of block.maps) {
          const s = sampleById.get(m.match_id);
          if (!s) continue;
          const detail = oosNet.predictDetail(s.features);
          preds.push({
            match: m,
            rawModelRadProb: detail.radiantProb,
            draftResidualLogit: detail.draftResidualLogit,
            ensembleStd: detail.ensembleStd,
            ratingUncertainty: s.ratingUncertainty,
          });
        }
      }

      setStatusNote(
        `Fetching minute-by-minute Polymarket CLOB prices for ${sortedMaps.length} individual maps...`
      );
      const priceRes = await fetchPolymarketBacktestPrices(
        sortedMaps,
        isTi2026Archive ? 'ti2026' : 'recent'
      );

      setRunLeague(targetLabel);
      setTrainCountUsed(lastTrainCount);
      setCalibrationTempUsed(lastCalTemp);
      setOosPredictions(preds);
      setHistoricalPrices(priceRes.prices);
      setStatusNote(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Backtest execution failed.');
      setStatusNote(null);
    } finally {
      setRunning(false);
    }
  };

  // Instant client-side bankroll simulation + paired bootstrap statistical significance
  const simulation = useMemo(() => {
    if (oosPredictions.length === 0) return null;

    const kellyMult =
      sizingMode === 'eighth-kelly'
        ? 0.125
        : sizingMode === 'half-kelly'
        ? 0.5
        : 0.25;

    const spread = spreadCents / 100;
    let bankroll = startingBankroll;
    let peak = startingBankroll;
    let trough = startingBankroll;
    let maxDrawdownPct = 0;

    let matchedMaps = 0;
    let betsPlaced = 0;
    let wins = 0;
    let losses = 0;
    let passed = 0;
    let totalWagered = 0;

    let rawModelCorrect = 0;
    let anchoredCorrect = 0;
    let marketCorrect = 0;
    let rawModelBrier = 0;
    let anchoredBrier = 0;
    let marketBrier = 0;

    let favBets = 0;
    let favWins = 0;
    let favPnl = 0;
    let dogBets = 0;
    let dogWins = 0;
    let dogPnl = 0;

    let lastLearnedBeta = DEFAULT_RISK_SETTINGS.draftResidualBeta;
    const priorBetaObs: Array<{
      marketMidRad: number;
      draftResidualLogit: number;
      radiantWin: number;
    }> = [];
    const statMapRecords: Array<{ modelProb: number; marketProb: number; outcome: number }> = [];
    const statBetRecords: Array<{ stake: number; pnl: number; expectedEvPct: number }> = [];

    const ledger: SimulatedLedgerRow[] = [];
    const equityCurve: Array<{ idx: number; label: string; bankroll: number }> = [
      { idx: 0, label: 'Start', bankroll: Number(startingBankroll.toFixed(2)) },
    ];

    for (const item of oosPredictions) {
      const priceRec = historicalPrices[item.match.match_id];
      if (!priceRec) continue;
      if (priceRec.isGame3ViaSeries && !includeGame3ViaSeries) continue;

      const midRad =
        entryTiming === 'post'
          ? priceRec.postDraftRadMid ?? priceRec.preDraftRadMid
          : priceRec.preDraftRadMid ?? priceRec.postDraftRadMid;
      if (midRad === null || midRad === undefined) continue;

      matchedMaps++;
      const y = item.match.radiant_win ? 1 : 0;

      const cRad = Math.min(0.99, Math.max(0.01, midRad + spread));
      const cDire = Math.min(0.99, Math.max(0.01, 1 - midRad + spread));
      const [devigMidRad] = powerDevig(cRad, cDire);

      // Strictly walk-forward MAP-learned beta_draft (uses ONLY maps already settled before this map)
      const activeBeta =
        draftBetaMode === 'auto'
          ? fitWalkForwardDraftBeta(priorBetaObs, DEFAULT_RISK_SETTINGS.draftResidualBeta, 2.5)
          : manualDraftBeta;
      lastLearnedBeta = activeBeta;

      const riskSettings: BettingRiskSettings = {
        marketAnchorWeight: marketAnchorPct / 100,
        draftResidualBeta: activeBeta,
        minEvPct,
        minSharePrice: minPriceCents / 100,
        kellyMultiplier: kellyMult,
        maxStakePct: DEFAULT_RISK_SETTINGS.maxStakePct,
        uncertaintyThrottle,
        takerFeePct,
      };

      const ev = evaluatePolymarketOdds(
        item.rawModelRadProb,
        cRad,
        cDire,
        'map',
        riskSettings,
        pricingMode === 'draft-residual' ? item.draftResidualLogit : null,
        item.ensembleStd,
        item.ratingUncertainty
      );

      // Record for paired bootstrap Brier / Log-Loss comparison vs power-devigged Polymarket
      statMapRecords.push({
        modelProb: ev.radiant.modelProb,
        marketProb: devigMidRad,
        outcome: y,
      });

      if ((item.rawModelRadProb >= 0.5 ? 1 : 0) === y) rawModelCorrect++;
      if ((ev.radiant.modelProb >= 0.5 ? 1 : 0) === y) anchoredCorrect++;
      if ((devigMidRad >= 0.5 ? 1 : 0) === y) marketCorrect++;
      rawModelBrier += (item.rawModelRadProb - y) ** 2;
      anchoredBrier += (ev.radiant.modelProb - y) ** 2;
      marketBrier += (devigMidRad - y) ** 2;

      // After evaluating this map, append outcome to prior history for future maps' beta_draft updates
      priorBetaObs.push({
        marketMidRad: devigMidRad,
        draftResidualLogit: item.draftResidualLogit,
        radiantWin: y,
      });

      const priceTs =
        entryTiming === 'post' && priceRec.hornTimestamp
          ? priceRec.hornTimestamp
          : item.match.start_time;
      const dateLabel = new Date(priceTs * 1000).toLocaleString(undefined, {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      });
      const gameLabel = priceRec.isGame3ViaSeries
        ? `G${priceRec.gameNum} (1–1)`
        : priceRec.seriesSize > 1
        ? `G${priceRec.gameNum}`
        : 'BO1';
      const matchup = `${item.match.radiant_name} vs ${item.match.dire_name}`;

      if (ev.recommendation === 'No Edge (Pass)') {
        passed++;
        const bestSide = ev.radiant.evPct >= ev.dire.evPct ? ev.radiant : ev.dire;
        ledger.push({
          matchId: item.match.match_id,
          dateLabel,
          matchup,
          gameLabel,
          rawModelSidePct: bestSide.rawModelProb * 100,
          anchoredSidePct: bestSide.modelProb * 100,
          marketAskCents: bestSide.effectiveCost * 100,
          evPct: bestSide.evPct,
          epistemicStdPct: item.ensembleStd * 100,
          appliedBeta: ev.appliedDraftBeta,
          pickSide: 'Pass',
          pickTeam: '—',
          stake: 0,
          stakePct: 0,
          won: null,
          pnl: 0,
          bankrollAfter: bankroll,
          passReason: ev.passReason,
        });
        continue;
      }

      const isRad = ev.recommendation === 'Buy Radiant';
      const sideEval = isRad ? ev.radiant : ev.dire;
      const bankrollBefore = bankroll;
      const stake =
        sizingMode === 'flat-5'
          ? Math.min(bankroll, 5)
          : bankroll * (sideEval.quarterKellyPct / 100);
      const stakePct = bankrollBefore > 0 ? (stake / bankrollBefore) * 100 : 0;

      if (stake <= 0.01) {
        passed++;
        continue;
      }

      const won = isRad ? item.match.radiant_win : !item.match.radiant_win;
      const pnl = won ? stake * (1 / sideEval.effectiveCost - 1) : -stake;
      bankroll = Math.max(0, bankroll + pnl);
      totalWagered += stake;
      betsPlaced++;
      if (won) wins++;
      else losses++;

      statBetRecords.push({
        stake,
        pnl,
        expectedEvPct: sideEval.evPct,
      });

      if (sideEval.marketPrice >= 0.5) {
        favBets++;
        if (won) favWins++;
        favPnl += pnl;
      } else {
        dogBets++;
        if (won) dogWins++;
        dogPnl += pnl;
      }

      if (bankroll > peak) peak = bankroll;
      if (bankroll < trough) trough = bankroll;
      const dd = peak > 0 ? ((peak - bankroll) / peak) * 100 : 0;
      if (dd > maxDrawdownPct) maxDrawdownPct = dd;

      ledger.push({
        matchId: item.match.match_id,
        dateLabel,
        matchup,
        gameLabel,
        rawModelSidePct: sideEval.rawModelProb * 100,
        anchoredSidePct: sideEval.modelProb * 100,
        marketAskCents: sideEval.effectiveCost * 100,
        evPct: sideEval.evPct,
        epistemicStdPct: item.ensembleStd * 100,
        appliedBeta: ev.appliedDraftBeta,
        pickSide: isRad ? 'Radiant' : 'Dire',
        pickTeam: isRad ? item.match.radiant_name : item.match.dire_name,
        stake,
        stakePct,
        won,
        pnl,
        bankrollAfter: bankroll,
        passReason: null,
      });

      equityCurve.push({
        idx: betsPlaced,
        label: `#${betsPlaced} ${dateLabel}`,
        bankroll: Number(bankroll.toFixed(2)),
      });
    }

    const stats = computeBacktestStatisticalDiagnostics({
      mapRecords: statMapRecords,
      betRecords: statBetRecords,
    });

    const netPnl = bankroll - startingBankroll;
    return {
      matchedMaps,
      betsPlaced,
      wins,
      losses,
      passed,
      winRatePct: betsPlaced > 0 ? (wins / betsPlaced) * 100 : 0,
      endingBankroll: bankroll,
      netPnl,
      roiOnBankrollPct: startingBankroll > 0 ? (netPnl / startingBankroll) * 100 : 0,
      totalWagered,
      roiOnTurnoverPct: totalWagered > 0 ? (netPnl / totalWagered) * 100 : 0,
      peak,
      trough,
      maxDrawdownPct,
      rawModelAccPct: matchedMaps > 0 ? (rawModelCorrect / matchedMaps) * 100 : 0,
      anchoredAccPct: matchedMaps > 0 ? (anchoredCorrect / matchedMaps) * 100 : 0,
      marketAccPct: matchedMaps > 0 ? (marketCorrect / matchedMaps) * 100 : 0,
      rawModelBrier: matchedMaps > 0 ? rawModelBrier / matchedMaps : 0,
      anchoredBrier: matchedMaps > 0 ? anchoredBrier / matchedMaps : 0,
      marketBrier: matchedMaps > 0 ? marketBrier / matchedMaps : 0,
      finalLearnedBeta: lastLearnedBeta,
      stats,
      fav: { bets: favBets, wins: favWins, pnl: favPnl },
      dog: { bets: dogBets, wins: dogWins, pnl: dogPnl },
      ledger,
      equityCurve,
    };
  }, [
    oosPredictions,
    historicalPrices,
    startingBankroll,
    pricingMode,
    draftBetaMode,
    manualDraftBeta,
    sizingMode,
    marketAnchorPct,
    minEvPct,
    minPriceCents,
    uncertaintyThrottle,
    takerFeePct,
    spreadCents,
    entryTiming,
    includeGame3ViaSeries,
  ]);

  const beatsMarketBrier =
    simulation && simulation.matchedMaps > 0
      ? simulation.stats.brierSkillScore > 0 && simulation.netPnl > 0
      : false;

  return (
    <div className="space-y-6">
      {/* Tournament Selector & Leak-Free Execution Bar */}
      <section className="bg-[#111827] border border-slate-800 rounded-lg p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Historical Polymarket Post-Draft Bankroll Backtester
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Zero-leakage chronological walk-forward refit of the 3-family stacked ensemble, power-devigged CLOB pricing, walk-forward learned β_draft shrinkage, and paired bootstrap significance testing.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <select
              aria-label="Select tournament to backtest"
              value={activeLeague}
              disabled={running}
              onChange={(e) => setSelectedLeague(e.target.value)}
              className="px-3 py-2 text-xs font-medium bg-[#0B0F17] border border-slate-700 rounded-md text-slate-100 focus:outline-none focus:border-amber-500 min-w-[260px]"
            >
              {tournaments.map((t) => {
                const isLiveRecent =
                  t.leagueName !== ALL_RECENT_POOLED_KEY &&
                  t.leagueName !== TI_2026_OPTION_KEY &&
                  Date.now() / 1000 - t.lastTime <= 36 * 3600;
                return (
                  <option key={t.leagueName} value={t.leagueName}>
                    {t.leagueName === ALL_RECENT_POOLED_KEY
                      ? `All Recent Tier-1 Events (Pooled OOS · ${t.maps.length} maps)`
                      : t.leagueName === TI_2026_OPTION_KEY
                      ? 'The International 2026 (147 maps · Aug 13–23)'
                      : `${t.leagueName} (${t.maps.length} ${t.maps.length === 1 ? 'map' : 'maps'}${isLiveRecent ? ' · Active' : ''})`}
                  </option>
                );
              })}
            </select>

            <button
              type="button"
              disabled={running || syncingMatches}
              onClick={async () => {
                setSyncingMatches(true);
                setErrorMsg(null);
                try {
                  await onSyncLatestMatches();
                } finally {
                  setSyncingMatches(false);
                }
              }}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 border border-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${syncingMatches ? 'animate-spin' : ''}`} />
              <span>{syncingMatches ? 'Syncing...' : 'Sync Matches'}</span>
            </button>

            <button
              type="button"
              disabled={running || !activeTournament}
              onClick={handleRunBacktest}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-slate-950 bg-amber-500 hover:bg-amber-400 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              {running ? (
                <>
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                  <span>Running Walk-Forward...</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5" />
                  <span>Run Leak-Free Backtest</span>
                </>
              )}
            </button>
          </div>
        </div>

        {statusNote && (
          <div className="text-xs font-mono text-amber-400 flex items-center gap-2">
            <RefreshCw className="w-3.5 h-3.5 animate-spin" />
            <span>{statusNote}</span>
          </div>
        )}

        {errorMsg && (
          <div className="p-3 text-xs text-red-200 bg-red-950/40 border border-red-900/60 rounded-md">
            {errorMsg}
          </div>
        )}

        {/* Interactive Risk Guardrail & Execution Friction Controls */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3 pt-4 border-t border-slate-800">
          <label className="block">
            <span className="text-[11px] text-slate-400">Starting Bankroll ($)</span>
            <input
              type="number"
              min={10}
              max={100000}
              step={10}
              value={startingBankroll}
              onChange={(e) => setStartingBankroll(Math.max(10, Number(e.target.value) || 100))}
              className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono bg-[#0B0F17] border border-slate-700 rounded text-slate-100 focus:outline-none focus:border-amber-500"
            />
          </label>

          <label className="block">
            <span className="text-[11px] text-slate-400">Pricing Engine</span>
            <select
              value={pricingMode}
              onChange={(e) => setPricingMode(e.target.value as typeof pricingMode)}
              className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono bg-[#0B0F17] border border-slate-700 rounded text-amber-300 focus:outline-none focus:border-amber-500"
            >
              <option value="draft-residual">Draft-Residual Edge</option>
              <option value="anchored-full">Full Model + Anchor</option>
            </select>
          </label>

          <label className="block">
            <span className="text-[11px] text-slate-400">
              {pricingMode === 'draft-residual'
                ? draftBetaMode === 'auto'
                  ? `Draft β (Auto MAP · ${simulation ? simulation.finalLearnedBeta.toFixed(2) : DEFAULT_RISK_SETTINGS.draftResidualBeta.toFixed(2)})`
                  : `Manual Draft β (${manualDraftBeta.toFixed(2)})`
                : `Market Anchor (${marketAnchorPct}%)`}
            </span>
            {pricingMode === 'draft-residual' ? (
              <div className="mt-1 flex items-center gap-1.5">
                <select
                  aria-label="Draft beta mode"
                  value={draftBetaMode}
                  onChange={(e) => setDraftBetaMode(e.target.value as 'auto' | 'manual')}
                  className="w-1/2 px-2 py-1.5 text-xs font-mono bg-[#0B0F17] border border-slate-700 rounded text-slate-100"
                >
                  <option value="auto">Auto OOF</option>
                  <option value="manual">Manual</option>
                </select>
                <input
                  type="number"
                  min={0.2}
                  max={1.8}
                  step={0.05}
                  disabled={draftBetaMode === 'auto'}
                  value={manualDraftBeta}
                  onChange={(e) =>
                    setManualDraftBeta(
                      Math.max(0.2, Math.min(1.8, Number(e.target.value) || DEFAULT_RISK_SETTINGS.draftResidualBeta))
                    )
                  }
                  className="w-1/2 px-2 py-1.5 text-xs font-mono bg-[#0B0F17] border border-slate-700 rounded text-slate-100 disabled:opacity-45"
                />
              </div>
            ) : (
              <input
                type="range"
                min={0}
                max={65}
                step={5}
                value={marketAnchorPct}
                onChange={(e) => setMarketAnchorPct(Number(e.target.value))}
                className="mt-2.5 w-full accent-amber-500"
              />
            )}
          </label>

          <label className="block">
            <span className="text-[11px] text-slate-400">Stake Sizing</span>
            <select
              value={sizingMode}
              onChange={(e) => setSizingMode(e.target.value as typeof sizingMode)}
              className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono bg-[#0B0F17] border border-slate-700 rounded text-slate-100 focus:outline-none focus:border-amber-500"
            >
              <option value="quarter-kelly">1/4-Kelly (σ-Discounted)</option>
              <option value="eighth-kelly">1/8-Kelly (Conservative)</option>
              <option value="half-kelly">1/2-Kelly (Aggressive)</option>
              <option value="flat-5">Flat $5/bet</option>
            </select>
          </label>

          <label className="block">
            <span className="text-[11px] text-slate-400">Uncertainty Throttle (σ)</span>
            <select
              value={uncertaintyThrottle}
              onChange={(e) => setUncertaintyThrottle(Number(e.target.value))}
              className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono bg-[#0B0F17] border border-slate-700 rounded text-slate-100 focus:outline-none focus:border-amber-500"
            >
              <option value={0}>Off (1.0× Kelly)</option>
              <option value={1.5}>Standard (1.5×)</option>
              <option value={2.5}>Strict (2.5×)</option>
            </select>
          </label>

          <label className="block">
            <span className="text-[11px] text-slate-400">Min EV Edge (+{minEvPct}%)</span>
            <input
              type="range"
              min={1}
              max={10}
              step={0.5}
              value={minEvPct}
              onChange={(e) => setMinEvPct(Number(e.target.value))}
              className="mt-2.5 w-full accent-amber-500"
            />
          </label>

          <label className="block">
            <span className="text-[11px] text-slate-400">Min Price ({minPriceCents}¢)</span>
            <input
              type="range"
              min={0}
              max={45}
              step={5}
              value={minPriceCents}
              onChange={(e) => setMinPriceCents(Number(e.target.value))}
              className="mt-2.5 w-full accent-amber-500"
            />
          </label>

          <label className="block">
            <span className="text-[11px] text-slate-400">Ask Spread / Taker Fee</span>
            <div className="mt-1 flex gap-1.5">
              <select
                aria-label="CLOB Ask Spread"
                value={spreadCents}
                onChange={(e) => setSpreadCents(Number(e.target.value))}
                className="w-1/2 px-2 py-1.5 text-xs font-mono bg-[#0B0F17] border border-slate-700 rounded text-slate-100"
              >
                <option value={0}>0¢ spd</option>
                <option value={1}>+1¢ spd</option>
                <option value={2}>+2¢ spd</option>
              </select>
              <select
                aria-label="Taker Friction"
                value={takerFeePct}
                onChange={(e) => setTakerFeePct(Number(e.target.value))}
                className="w-1/2 px-2 py-1.5 text-xs font-mono bg-[#0B0F17] border border-slate-700 rounded text-slate-100"
              >
                <option value={0}>0% fee</option>
                <option value={0.5}>0.5% fee</option>
                <option value={1.0}>1.0% fee</option>
              </select>
            </div>
          </label>

          <label className="block">
            <span className="text-[11px] text-slate-400">Execution Timing</span>
            <select
              aria-label="Entry Timing"
              value={entryTiming}
              onChange={(e) => setEntryTiming(e.target.value as 'post' | 'pre')}
              className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono bg-[#0B0F17] border border-slate-700 rounded text-slate-100"
            >
              <option value="post">0:00 Horn (Post-Draft)</option>
              <option value="pre">Pre-Draft (+1m)</option>
            </select>
          </label>

          <label className="flex items-center gap-2 pt-4 text-xs text-slate-300 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={includeGame3ViaSeries}
              onChange={(e) => setIncludeGame3ViaSeries(e.target.checked)}
              className="rounded border-slate-600 bg-[#0B0F17] accent-amber-500"
            />
            <span>Include G3 (1–1)</span>
          </label>
        </div>
      </section>

      {simulation && simulation.matchedMaps > 0 ? (
        <>
          {/* Real-Money Readiness Benchmark Banner */}
          {(() => {
            const isSmallSample = simulation.matchedMaps < 150;
            const showGreenBanner = !isSmallSample && beatsMarketBrier;
            return (
              <section
                className={`rounded-lg p-4 border flex flex-col lg:flex-row lg:items-center justify-between gap-4 ${
                  showGreenBanner
                    ? 'bg-emerald-950/25 border-emerald-800/60'
                    : isSmallSample
                    ? 'bg-slate-900/70 border-slate-700'
                    : 'bg-amber-950/25 border-amber-800/60'
                }`}
              >
                <div className="flex items-start gap-3">
                  {showGreenBanner ? (
                    <ShieldCheck className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
                  ) : (
                    <ShieldAlert
                      className={`w-5 h-5 shrink-0 mt-0.5 ${
                        isSmallSample ? 'text-slate-400' : 'text-amber-400'
                      }`}
                    />
                  )}
                  <div>
                    <div className="text-sm font-semibold text-slate-100">
                      {isSmallSample
                        ? `Small Sample (${simulation.matchedMaps} maps) — Insufficient Statistical Power on ${runLeague}`
                        : beatsMarketBrier
                        ? `Positive Out-of-Sample Skill & P&L on ${runLeague}`
                        : `Market Efficiency Warning — ${runLeague}`}
                    </div>
                    <p className="text-xs text-slate-300 mt-0.5 leading-relaxed">
                      Walk-forward refit up to <strong className="font-mono">{trainCountUsed}</strong> post-burn-in prior maps (T ={' '}
                      <strong className="font-mono">{calibrationTempUsed.toFixed(2)}</strong> · Final β_draft ={' '}
                      <strong className="font-mono">{simulation.finalLearnedBeta.toFixed(2)}</strong>). Evaluated on{' '}
                      <strong className="font-mono">{simulation.matchedMaps}</strong> priced maps after{' '}
                      <strong className="font-mono">+{spreadCents}¢</strong> spread and{' '}
                      <strong className="font-mono">{takerFeePct.toFixed(1)}%</strong> taker friction.{' '}
                      {isSmallSample
                        ? 'Fewer than 150 maps is too noisy to judge edge vs market — pool all events or rely on the 24/7 live forward ledger.'
                        : beatsMarketBrier
                        ? simulation.stats.brierPValue <= 0.1
                          ? 'Paired bootstrap confirms Brier improvement over power-devigged Polymarket closing prices.'
                          : 'Positive Brier Skill Score and bankroll growth, though check bootstrap p-value before scaling stakes.'
                        : 'Power-devigged Polymarket closing lines beat or tied the model on this sample. Pool multiple Tier-1 events or tighten EV/uncertainty guardrails before deploying capital.'}
                    </p>
                  </div>
                </div>

            <div className="flex items-center gap-5 shrink-0 font-mono tabular-nums text-xs border-t lg:border-t-0 lg:border-l border-slate-800 pt-3 lg:pt-0 lg:pl-5">
              <div>
                <div className="text-[11px] text-slate-400">
                  {pricingMode === 'draft-residual' ? 'Draft-Residual' : 'Anchored Model'}
                </div>
                <div
                  className={`text-sm font-semibold mt-0.5 ${
                    simulation.anchoredBrier < simulation.marketBrier
                      ? 'text-emerald-400'
                      : 'text-slate-100'
                  }`}
                >
                  {simulation.anchoredAccPct.toFixed(1)}% · {simulation.anchoredBrier.toFixed(4)}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-400">Power-Devig Mkt</div>
                <div className="text-sm font-semibold text-amber-400 mt-0.5">
                  {simulation.marketAccPct.toFixed(1)}% · {simulation.marketBrier.toFixed(4)}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-400">Standalone Model</div>
                <div className="text-sm font-semibold text-slate-300 mt-0.5">
                  {simulation.rawModelAccPct.toFixed(1)}% · {simulation.rawModelBrier.toFixed(4)}
                </div>
              </div>
            </div>
          </section>
            );
          })()}

          {/* 4-Column Quantitative Statistical Significance Strip */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-[#111827] border border-slate-800 rounded-lg p-4">
              <div className="text-xs text-slate-400">Brier Skill Score (vs Market)</div>
              <div
                className={`text-xl font-bold font-mono tabular-nums mt-1 ${
                  simulation.stats.brierSkillScore > 0 ? 'text-emerald-400' : 'text-red-400'
                }`}
              >
                {simulation.stats.brierSkillScore >= 0 ? '+' : ''}
                {(simulation.stats.brierSkillScore * 100).toFixed(2)}%
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-400 mt-1">
                Bootstrap p = {simulation.stats.brierPValue.toFixed(3)} · 2,000 resamples
              </div>
            </div>

            <div className="bg-[#111827] border border-slate-800 rounded-lg p-4">
              <div className="text-xs text-slate-400">Log-Loss Δ (Market − Model)</div>
              <div
                className={`text-xl font-bold font-mono tabular-nums mt-1 ${
                  simulation.stats.logLossDelta > 0 ? 'text-emerald-400' : 'text-red-400'
                }`}
              >
                {simulation.stats.logLossDelta >= 0 ? '+' : ''}
                {simulation.stats.logLossDelta.toFixed(4)}
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-400 mt-1">
                Model {simulation.stats.modelLogLoss.toFixed(4)} · Mkt{' '}
                {simulation.stats.marketLogLoss.toFixed(4)}
              </div>
            </div>

            <div className="bg-[#111827] border border-slate-800 rounded-lg p-4">
              <div className="text-xs text-slate-400">Trade Sharpe & ROI Significance</div>
              <div
                className={`text-xl font-bold font-mono tabular-nums mt-1 ${
                  simulation.stats.sharpeRatio > 0 ? 'text-emerald-400' : 'text-red-400'
                }`}
              >
                {simulation.stats.sharpeRatio >= 0 ? '+' : ''}
                {simulation.stats.sharpeRatio.toFixed(2)}
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-400 mt-1">
                ROI Bootstrap p = {simulation.stats.roiPValue.toFixed(3)} · {simulation.betsPlaced} trades
              </div>
            </div>

            <div className="bg-[#111827] border border-slate-800 rounded-lg p-4">
              <div className="text-xs text-slate-400">Expected EV vs Realized ROI</div>
              <div className="text-xl font-bold font-mono tabular-nums text-slate-100 mt-1">
                +{simulation.stats.expectedEvPct.toFixed(1)}%{' '}
                <span className="text-slate-500 text-sm font-normal">→</span>{' '}
                <span
                  className={
                    simulation.stats.realizedRoiPct >= 0 ? 'text-emerald-400' : 'text-red-400'
                  }
                >
                  {simulation.stats.realizedRoiPct >= 0 ? '+' : ''}
                  {simulation.stats.realizedRoiPct.toFixed(1)}%
                </span>
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-400 mt-1">
                Walk-Forward β = {simulation.finalLearnedBeta.toFixed(2)} · σ-Throttle {uncertaintyThrottle}×
              </div>
            </div>
          </div>

          {/* 4-Column Bankroll KPI Strip */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-[#111827] border border-slate-800 rounded-lg p-4">
              <div className="text-xs text-slate-400">Ending Bankroll</div>
              <div
                className={`text-2xl font-bold font-mono tabular-nums mt-1 ${
                  simulation.netPnl >= 0 ? 'text-emerald-400' : 'text-red-400'
                }`}
              >
                ${simulation.endingBankroll.toFixed(2)}
              </div>
              <div className="text-xs font-mono tabular-nums text-slate-400 mt-1">
                {simulation.netPnl >= 0 ? '+' : ''}${simulation.netPnl.toFixed(2)} (
                {simulation.roiOnBankrollPct >= 0 ? '+' : ''}
                {simulation.roiOnBankrollPct.toFixed(1)}%)
              </div>
            </div>

            <div className="bg-[#111827] border border-slate-800 rounded-lg p-4">
              <div className="text-xs text-slate-400">Bets Placed / Win Rate</div>
              <div className="text-2xl font-bold font-mono tabular-nums text-slate-100 mt-1">
                {simulation.wins}W–{simulation.losses}L
              </div>
              <div className="text-xs font-mono tabular-nums text-slate-400 mt-1">
                {simulation.betsPlaced} bets · {simulation.passed} passed · Turnover ROI{' '}
                {simulation.roiOnTurnoverPct >= 0 ? '+' : ''}
                {simulation.roiOnTurnoverPct.toFixed(1)}%
              </div>
            </div>

            <div className="bg-[#111827] border border-slate-800 rounded-lg p-4">
              <div className="text-xs text-slate-400">Peak & Max Drawdown</div>
              <div className="text-2xl font-bold font-mono tabular-nums text-slate-100 mt-1">
                -{simulation.maxDrawdownPct.toFixed(1)}%
              </div>
              <div className="text-xs font-mono tabular-nums text-slate-400 mt-1">
                Peak ${simulation.peak.toFixed(2)} · Trough ${simulation.trough.toFixed(2)}
              </div>
            </div>

            <div className="bg-[#111827] border border-slate-800 rounded-lg p-4">
              <div className="text-xs text-slate-400">Favorites vs Underdogs</div>
              <div className="text-xs font-mono tabular-nums mt-2 space-y-1">
                <div className="flex justify-between">
                  <span className="text-slate-400">
                    Fav (≥50¢): {simulation.fav.wins}W–{simulation.fav.bets - simulation.fav.wins}L
                  </span>
                  <span
                    className={
                      simulation.fav.pnl >= 0
                        ? 'text-emerald-400 font-semibold'
                        : 'text-red-400 font-semibold'
                    }
                  >
                    {simulation.fav.pnl >= 0 ? '+' : ''}${simulation.fav.pnl.toFixed(2)}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">
                    Dog (&lt;50¢): {simulation.dog.wins}W–{simulation.dog.bets - simulation.dog.wins}L
                  </span>
                  <span
                    className={
                      simulation.dog.pnl >= 0
                        ? 'text-emerald-400 font-semibold'
                        : 'text-red-400 font-semibold'
                    }
                  >
                    {simulation.dog.pnl >= 0 ? '+' : ''}${simulation.dog.pnl.toFixed(2)}
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* Bankroll Equity Curve Chart */}
          <section className="bg-[#111827] border border-slate-800 rounded-lg p-5">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Compounding Bankroll Equity Curve
                </h3>
                <p className="text-xs text-slate-400 mt-0.5">
                  Chronological net equity across {simulation.betsPlaced} executed post-draft trades (
                  {entryTiming === 'post' ? '0:00 Horn CLOB 1m' : 'Pre-draft +1m'} + {spreadCents}¢ spread + {takerFeePct.toFixed(1)}% fee)
                </p>
              </div>
            </div>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart
                  data={simulation.equityCurve}
                  margin={{ top: 8, right: 16, left: -8, bottom: 0 }}
                >
                  <defs>
                    <linearGradient id="bankrollFill" x1="0" y1="0" x2="0" y2="1">
                      <stop
                        offset="5%"
                        stopColor={simulation.netPnl >= 0 ? '#10b981' : '#f59e0b'}
                        stopOpacity={0.3}
                      />
                      <stop
                        offset="95%"
                        stopColor={simulation.netPnl >= 0 ? '#10b981' : '#f59e0b'}
                        stopOpacity={0.0}
                      />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="label"
                    stroke="#64748b"
                    tick={{ fontSize: 11, fontFamily: 'JetBrains Mono' }}
                    minTickGap={24}
                  />
                  <YAxis
                    stroke="#64748b"
                    domain={['auto', 'auto']}
                    tickFormatter={(v) => `$${v}`}
                    tick={{ fontSize: 11, fontFamily: 'JetBrains Mono' }}
                  />
                  <Tooltip
                    formatter={(val) => [`$${Number(val ?? 0).toFixed(2)}`, 'Bankroll']}
                    contentStyle={{
                      backgroundColor: '#0b0f17',
                      borderColor: '#334155',
                      fontSize: '12px',
                      fontFamily: 'JetBrains Mono',
                    }}
                  />
                  <ReferenceLine y={startingBankroll} stroke="#475569" strokeDasharray="4 4" />
                  <Area
                    type="monotone"
                    dataKey="bankroll"
                    stroke={simulation.netPnl >= 0 ? '#10b981' : '#f59e0b'}
                    strokeWidth={2}
                    fill="url(#bankrollFill)"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </section>

          {/* Complete Map-by-Map Ledger */}
          <section className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
            <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Individual Map Trade Ledger ({simulation.ledger.length} priced maps)
                </h3>
                <p className="text-xs text-slate-400 mt-0.5">
                  Stacked model probability, residual-adjusted probability, effective ask cost (incl. spread + fee), epistemic ±σ, EV %, and realized P&L
                </p>
              </div>
            </div>

            <div className="overflow-x-auto max-h-[480px] overflow-y-auto">
              <table className="w-full text-left border-collapse">
                <thead className="sticky top-0 bg-[#0E1420] z-10">
                  <tr className="border-b border-slate-800 text-[11px] font-medium text-slate-400">
                    <th className="py-2.5 px-4">
                      {entryTiming === 'post' ? '0:00 Horn' : 'Lobby Start'}
                    </th>
                    <th className="py-2.5 px-4">Matchup</th>
                    <th className="py-2.5 px-3">Map</th>
                    <th className="py-2.5 px-3">Pick</th>
                    <th className="py-2.5 px-3 text-right">Raw / Fair</th>
                    <th className="py-2.5 px-3 text-right">±σ</th>
                    <th className="py-2.5 px-3 text-right">Eff Ask</th>
                    <th className="py-2.5 px-3 text-right">EV %</th>
                    <th className="py-2.5 px-3 text-right">Stake</th>
                    <th className="py-2.5 px-3 text-right">Result</th>
                    <th className="py-2.5 px-4 text-right">Bankroll</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 text-xs font-mono tabular-nums">
                  {simulation.ledger.map((row) => (
                    <tr key={row.matchId} className="hover:bg-slate-800/30">
                      <td className="py-2.5 px-4 text-slate-400 whitespace-nowrap">
                        {row.dateLabel}
                      </td>
                      <td className="py-2.5 px-4 font-sans text-slate-200 max-w-[210px] truncate">
                        {row.matchup}
                      </td>
                      <td className="py-2.5 px-3 text-slate-400 whitespace-nowrap">
                        {row.gameLabel}
                      </td>
                      <td className="py-2.5 px-3 font-sans whitespace-nowrap">
                        {row.pickSide === 'Pass' ? (
                          <span className="text-slate-500 text-[11px]">
                            {row.passReason || 'Pass'}
                          </span>
                        ) : (
                          <span
                            className={
                              row.pickSide === 'Radiant'
                                ? 'text-emerald-400 font-medium'
                                : 'text-red-400 font-medium'
                            }
                          >
                            {row.pickTeam}
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-300 whitespace-nowrap">
                        {row.rawModelSidePct.toFixed(1)}% /{' '}
                        <span className="text-slate-100 font-semibold">
                          {row.anchoredSidePct.toFixed(1)}%
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-400">
                        {row.epistemicStdPct.toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-300">
                        {row.marketAskCents.toFixed(1)}¢
                      </td>
                      <td
                        className={`py-2.5 px-3 text-right ${
                          row.evPct >= minEvPct ? 'text-emerald-400' : 'text-slate-500'
                        }`}
                      >
                        {row.evPct >= 0 ? '+' : ''}
                        {row.evPct.toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-200 whitespace-nowrap">
                        {row.stake > 0 ? (
                          <span>
                            {row.stakePct.toFixed(2)}%{' '}
                            <span className="text-slate-400">(${row.stake.toFixed(2)})</span>
                          </span>
                        ) : (
                          '—'
                        )}
                      </td>
                      <td
                        className={`py-2.5 px-3 text-right font-semibold whitespace-nowrap ${
                          row.won === true
                            ? 'text-emerald-400'
                            : row.won === false
                            ? 'text-red-400'
                            : 'text-slate-500'
                        }`}
                      >
                        {row.won === null
                          ? 'PASS'
                          : `${row.pnl >= 0 ? '+' : ''}$${row.pnl.toFixed(2)}`}
                      </td>
                      <td className="py-2.5 px-4 text-right text-slate-100">
                        ${row.bankrollAfter.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      ) : (
        <section className="bg-[#111827] border border-slate-800 rounded-lg p-10 text-center space-y-2">
          <div className="text-sm font-medium text-slate-200">
            {runLeague && simulation?.matchedMaps === 0
              ? `No archived Polymarket individual-map markets were found for ${runLeague}.`
              : 'Select Pooled Tier-1 Events or a single tournament above and click Run Leak-Free Backtest'}
          </div>
          <p className="text-xs text-slate-400 max-w-lg mx-auto">
            Pooling recent Tier-1 events evaluates statistical significance (Brier Skill Score & paired bootstrap p-values) across a larger out-of-sample Polymarket CLOB dataset.
          </p>
        </section>
      )}
    </div>
  );
}
