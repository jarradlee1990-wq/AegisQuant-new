import { ArrowLeftRight, RefreshCw, Search } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  DEFAULT_RISK_SETTINGS,
  evaluatePolymarketOdds,
  findMatchingPolymarketEvent,
} from '../ml/evMath';
import {
  buildLiveMatchFeatures,
  extractLastPickInfo,
  type SeasonKnowledgeBase,
} from '../ml/featureEngine';
import type { DotaMatchNeuralNet } from '../ml/neuralNet';
import {
  fetchHeadToHead,
  fetchHeroesBatchMatchups,
  fetchMatchById,
  fetchPlayersBatchPerformance,
  fetchPolymarketBacktestPrices,
  fetchTeamProfile,
} from '../services/openDotaClient';
import type {
  HeadToHeadResponse,
  HeroMatchupEntry,
  HeroStat,
  LiveOpenDotaMatch,
  LivePredictionResult,
  PlayerPerformanceResponse,
  PlayerSlotAssignment,
  PolymarketEvent,
  PolymarketMarketLine,
  ProMatchRecord,
  ProTeam,
  SelectedPolymarketOdds,
  TeamProfileResponse,
  TrainingSample,
} from '../types/dota';
import { HeroAvatar, TeamLogo } from './HeroAvatar';
import { HeroPickerModal } from './HeroPickerModal';

export interface PendingLiveLoad {
  liveMatch: LiveOpenDotaMatch;
  matchedOdds: SelectedPolymarketOdds | null;
}

export interface PendingPolymarketLoad {
  event: PolymarketEvent;
  market: PolymarketMarketLine;
  teamA: ProTeam | null;
  teamB: ProTeam | null;
}

export interface GameStartSnapshot {
  matchId: string;
  capturedAt: number;
  gameTimeSec: number;
  action: 'PLACE BET' | 'LEAVE IT';
  sideName: string;
  marketLabel: string;
  askPriceCents: number;
  modelProbPct: number;
  evPct: number;
  quarterKellyPct: number;
  reason: string;
  detailed: boolean;
}

const SNAPSHOT_STORAGE_KEY = 'aegis_game_start_snapshots_v1';

function loadSavedSnapshots(): Record<string, GameStartSnapshot> {
  try {
    const raw = window.localStorage.getItem(SNAPSHOT_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, GameStartSnapshot>;
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

function saveSnapshots(map: Record<string, GameStartSnapshot>): void {
  try {
    const entries = Object.entries(map)
      .sort((a, b) => b[1].capturedAt - a[1].capturedAt)
      .slice(0, 60);
    window.localStorage.setItem(SNAPSHOT_STORAGE_KEY, JSON.stringify(Object.fromEntries(entries)));
  } catch {
    // ignore storage quota errors
  }
}

function slotsSignature(slots: PlayerSlotAssignment[]): string {
  return slots.map((s) => `${s.accountId ?? 0}:${s.heroId ?? 0}:${s.playerName}`).join('|');
}

interface MatchPredictorViewProps {
  heroes: HeroStat[];
  teams: ProTeam[];
  matches: ProMatchRecord[];
  archiveMatches: ProMatchRecord[];
  liveMatches: LiveOpenDotaMatch[];
  loadingLive: boolean;
  onRefreshLive: () => void;
  onSilentRefreshOdds: () => void;
  proPlayerNames: Record<number, string>;
  kb: SeasonKnowledgeBase | null;
  samples: TrainingSample[];
  neuralNet: DotaMatchNeuralNet;
  modelVersion: number;
  inspectedMatch: ProMatchRecord | null;
  onClearInspectedMatch: () => void;
  onRefreshMatches: () => void;
  refreshingMatches: boolean;
  polymarketEvents: PolymarketEvent[];
  pendingLiveLoad: PendingLiveLoad | null;
  onClearPendingLiveLoad: () => void;
  pendingPolymarketLoad: PendingPolymarketLoad | null;
  onClearPendingPolymarketLoad: () => void;
}

const ROLE_LABELS = ['Pos 1 · Carry', 'Pos 2 · Mid', 'Pos 3 · Offlane', 'Pos 4 · Soft Sup', 'Pos 5 · Hard Sup'];

function makeEmptySlots(): PlayerSlotAssignment[] {
  return ROLE_LABELS.map((_, idx) => ({
    accountId: null,
    playerName: `Player ${idx + 1}`,
    heroId: null,
  }));
}

export function MatchPredictorView({
  heroes,
  teams,
  matches,
  archiveMatches,
  liveMatches,
  loadingLive,
  onRefreshLive,
  onSilentRefreshOdds,
  proPlayerNames,
  kb,
  samples,
  neuralNet,
  modelVersion,
  inspectedMatch,
  onClearInspectedMatch,
  onRefreshMatches,
  refreshingMatches,
  polymarketEvents,
  pendingLiveLoad,
  onClearPendingLiveLoad,
  pendingPolymarketLoad,
  onClearPendingPolymarketLoad,
}: MatchPredictorViewProps) {
  const [radiantTeamId, setRadiantTeamId] = useState<number | null>(null);
  const [direTeamId, setDireTeamId] = useState<number | null>(null);
  const [radiantSlots, setRadiantSlots] = useState<PlayerSlotAssignment[]>(makeEmptySlots);
  const [direSlots, setDireSlots] = useState<PlayerSlotAssignment[]>(makeEmptySlots);
  const [lastPickSide, setLastPickSide] = useState<'radiant' | 'dire' | 'unknown'>('unknown');
  const [lastPickHeroId, setLastPickHeroId] = useState<number | null>(null);

  const [radiantProfile, setRadiantProfile] = useState<TeamProfileResponse | null>(null);
  const [direProfile, setDireProfile] = useState<TeamProfileResponse | null>(null);
  const [headToHead, setHeadToHead] = useState<HeadToHeadResponse | null>(null);
  const [livePlayerPerf, setLivePlayerPerf] = useState<Record<number, PlayerPerformanceResponse>>({});
  const [liveHeroMatchups, setLiveHeroMatchups] = useState<Record<number, HeroMatchupEntry[]>>({});

  const [syncingTeam, setSyncingTeam] = useState(false);
  const [syncingPlayers, setSyncingPlayers] = useState(false);
  const [matchIdInput, setMatchIdInput] = useState('');
  const [matchLookupError, setMatchLookupError] = useState<string | null>(null);
  const [loadingMatchLookup, setLoadingMatchLookup] = useState(false);
  const [loadedMatchMeta, setLoadedMatchMeta] = useState<{
    matchId: number;
    league: string;
    actualRadiantWin: boolean;
    match: ProMatchRecord;
  } | null>(null);
  const [loadedLiveMatchId, setLoadedLiveMatchId] = useState<string | null>(null);
  const userPickedMatchRef = useRef(false);
  const [liveBannerMeta, setLiveBannerMeta] = useState<{
    label: string;
    detail: string;
  } | null>(null);

  // Polymarket Odds & EV state (prices in cents 1..99)
  const [radCentsInput, setRadCentsInput] = useState<string>('50.0');
  const [direCentsInput, setDireCentsInput] = useState<string>('50.0');
  const [oddsMarketType, setOddsMarketType] = useState<'map' | 'series'>('map');
  const [activePolyMeta, setActivePolyMeta] = useState<{
    eventTitle: string;
    marketLabel: string;
    liquidity: number;
    volume: number;
    source: 'polymarket' | 'manual';
  } | null>(null);
  const [manualOddsTouched, setManualOddsTouched] = useState(false);
  const [bankrollUsd, setBankrollUsd] = useState<number>(() => {
    try {
      const saved = Number(window.localStorage.getItem('aegis_bankroll_usd'));
      return Number.isFinite(saved) && saved >= 1 ? saved : 100;
    } catch {
      return 100;
    }
  });

  const [gameStartSnapshots, setGameStartSnapshots] = useState<Record<string, GameStartSnapshot>>(
    loadSavedSnapshots
  );
  const lastDraftRefreshKeyRef = useRef<string | null>(null);

  const [pickerTarget, setPickerTarget] = useState<{
    side: 'radiant' | 'dire';
    slotIdx: number;
  } | null>(null);

  const heroMap = useMemo(() => {
    const map = new Map<number, HeroStat>();
    for (const h of heroes) map.set(h.id, h);
    return map;
  }, [heroes]);

  const teamMap = useMemo(() => {
    const map = new Map<number, ProTeam>();
    for (const t of teams) map.set(t.team_id, t);
    return map;
  }, [teams]);

  const applyProMatchToDraft = (match: ProMatchRecord) => {
    setRadiantTeamId(match.radiant_team_id || null);
    setDireTeamId(match.dire_team_id || null);

    const radPlayers = match.players.filter((p) => p.player_slot < 128).slice(0, 5);
    const direPlayers = match.players.filter((p) => p.player_slot >= 128).slice(0, 5);

    const buildSlots = (
      sidePlayers: ProMatchRecord['players'],
      fallbackHeroes: number[]
    ): PlayerSlotAssignment[] =>
      Array.from({ length: 5 }, (_, idx) => {
        const p = sidePlayers[idx];
        const accId = p?.account_id ?? null;
        const name =
          p?.name ||
          (accId ? proPlayerNames[accId] : undefined) ||
          (accId ? `Player #${accId}` : `Player ${idx + 1}`);
        return {
          accountId: accId,
          playerName: name,
          heroId: p?.hero_id || fallbackHeroes[idx] || null,
        };
      });

    setRadiantSlots(buildSlots(radPlayers, match.radiant_heroes));
    setDireSlots(buildSlots(direPlayers, match.dire_heroes));
    const lp = extractLastPickInfo(match.picks_bans);
    setLastPickSide(lp.side);
    setLastPickHeroId(lp.heroId);
    setLoadedMatchMeta({
      matchId: match.match_id,
      league: match.league_name,
      actualRadiantWin: match.radiant_win,
      match,
    });
    setLoadedLiveMatchId(null);
    setLiveBannerMeta(null);
    setActivePolyMeta(null);
    setManualOddsTouched(false);
  };

  const applyLiveMatchToDraft = (
    liveMatch: LiveOpenDotaMatch,
    matchedOdds?: SelectedPolymarketOdds | null
  ) => {
    setRadiantTeamId(liveMatch.radiant_team_id || null);
    setDireTeamId(liveMatch.dire_team_id || null);

    const radP = liveMatch.players.filter((p) => p.team === 0).slice(0, 5);
    const direP = liveMatch.players.filter((p) => p.team === 1).slice(0, 5);

    setRadiantSlots(
      Array.from({ length: 5 }, (_, idx) => ({
        accountId: radP[idx]?.account_id ?? null,
        playerName: radP[idx]?.name ?? `Player ${idx + 1}`,
        heroId: radP[idx]?.hero_id || null,
      }))
    );
    setDireSlots(
      Array.from({ length: 5 }, (_, idx) => ({
        accountId: direP[idx]?.account_id ?? null,
        playerName: direP[idx]?.name ?? `Player ${idx + 1}`,
        heroId: direP[idx]?.hero_id || null,
      }))
    );
    setLoadedMatchMeta(null);
    setLoadedLiveMatchId(liveMatch.match_id);
    setLastPickSide('unknown');
    setLastPickHeroId(null);

    // Auto-match exact Polymarket map line (e.g., Game 2 Winner / Game 3 Decider)
    let resolvedOdds = matchedOdds ?? null;
    if (!resolvedOdds && polymarketEvents.length > 0) {
      const matched = findMatchingPolymarketEvent(
        liveMatch.radiant_name,
        liveMatch.dire_name,
        polymarketEvents,
        'map',
        liveMatch.map_number
      );
      if (matched) {
        resolvedOdds = {
          eventTitle: matched.event.title,
          marketLabel: matched.market.label,
          marketType: matched.market.marketType,
          radiantTeamLabel: liveMatch.radiant_name,
          direTeamLabel: liveMatch.dire_name,
          radiantPrice: matched.swapped ? matched.market.prices[1] : matched.market.prices[0],
          direPrice: matched.swapped ? matched.market.prices[0] : matched.market.prices[1],
          liquidity: matched.market.liquidity,
          volume: matched.market.volume,
        };
      }
    }

    const pickedCount = liveMatch.players.filter((p) => p.hero_id > 0).length;
    setLiveBannerMeta({
      label: `${liveMatch.source ?? 'Live'}${liveMatch.map_number ? ` · Game ${liveMatch.map_number}` : ''}${
        resolvedOdds ? ` · ${resolvedOdds.marketLabel}` : ''
      }`,
      detail: `${liveMatch.radiant_name} vs ${liveMatch.dire_name} · ${
        liveMatch.game_time <= 0
          ? `Live Draft (${pickedCount}/10 heroes)`
          : `${Math.floor(liveMatch.game_time / 60)}:${String(liveMatch.game_time % 60).padStart(2, '0')} in-game · Score ${liveMatch.radiant_score}-${liveMatch.dire_score}`
      }`,
    });

    if (resolvedOdds) {
      setRadCentsInput((resolvedOdds.radiantPrice * 100).toFixed(1));
      setDireCentsInput((resolvedOdds.direPrice * 100).toFixed(1));
      setOddsMarketType(resolvedOdds.marketType);
      setActivePolyMeta({
        eventTitle: resolvedOdds.eventTitle,
        marketLabel: resolvedOdds.marketLabel,
        liquidity: resolvedOdds.liquidity,
        volume: resolvedOdds.volume,
        source: 'polymarket',
      });
      setManualOddsTouched(true);
    } else {
      setManualOddsTouched(false);
    }
  };

  // Handle incoming live match, upcoming Polymarket match, historical backtest match, or initial seed
  useEffect(() => {
    if (pendingLiveLoad) {
      userPickedMatchRef.current = true;
      applyLiveMatchToDraft(pendingLiveLoad.liveMatch, pendingLiveLoad.matchedOdds);
      onClearPendingLiveLoad();
      return;
    }

    if (pendingPolymarketLoad) {
      userPickedMatchRef.current = true;
      const { event, market, teamA, teamB } = pendingPolymarketLoad;
      setLoadedMatchMeta(null);
      setLoadedLiveMatchId(null);
      setLiveBannerMeta({
        label: `Polymarket ${market.label}`,
        detail: `${event.title.replace(/^Dota 2:\s*/i, '')} — select heroes below as the draft unfolds`,
      });
      setRadiantSlots(makeEmptySlots());
      setDireSlots(makeEmptySlots());
      setLastPickSide('unknown');
      setLastPickHeroId(null);
      setRadiantTeamId(teamA?.team_id ?? null);
      setDireTeamId(teamB?.team_id ?? null);

      setRadCentsInput((market.prices[0] * 100).toFixed(1));
      setDireCentsInput((market.prices[1] * 100).toFixed(1));
      setOddsMarketType(market.marketType);
      setActivePolyMeta({
        eventTitle: event.title,
        marketLabel: market.label,
        liquidity: market.liquidity,
        volume: market.volume,
        source: 'polymarket',
      });
      setManualOddsTouched(true);

      // Populate active 5-player rosters (prefer newest match lineup to capture live stand-ins like Malr1ne)
      const findRecentLineup = (teamId: number): PlayerSlotAssignment[] | null => {
        const recent = matches.find(
          (m) => m.radiant_team_id === teamId || m.dire_team_id === teamId
        );
        if (!recent) return null;
        const isRad = recent.radiant_team_id === teamId;
        const sidePlayers = recent.players
          .filter((p) => (isRad ? p.player_slot < 128 : p.player_slot >= 128))
          .slice(0, 5);
        if (sidePlayers.length < 5) return null;
        return sidePlayers.map((p, idx) => ({
          accountId: p.account_id ?? null,
          playerName:
            p.name ||
            (p.account_id ? proPlayerNames[p.account_id] : undefined) ||
            `Player ${idx + 1}`,
          heroId: null,
        }));
      };

      if (teamA) {
        const recentA = findRecentLineup(teamA.team_id);
        if (recentA) {
          setRadiantSlots(recentA);
        } else {
          fetchTeamProfile(teamA.team_id)
            .then((prof) => {
              const roster = prof.players.slice(0, 5);
              if (roster.length > 0) {
                setRadiantSlots(
                  Array.from({ length: 5 }, (_, idx) => ({
                    accountId: roster[idx]?.account_id ?? null,
                    playerName: roster[idx]?.name ?? `Player ${idx + 1}`,
                    heroId: null,
                  }))
                );
              }
            })
            .catch(() => {});
        }
      }
      if (teamB) {
        const recentB = findRecentLineup(teamB.team_id);
        if (recentB) {
          setDireSlots(recentB);
        } else {
          fetchTeamProfile(teamB.team_id)
            .then((prof) => {
              const roster = prof.players.slice(0, 5);
              if (roster.length > 0) {
                setDireSlots(
                  Array.from({ length: 5 }, (_, idx) => ({
                    accountId: roster[idx]?.account_id ?? null,
                    playerName: roster[idx]?.name ?? `Player ${idx + 1}`,
                    heroId: null,
                  }))
                );
              }
            })
            .catch(() => {});
        }
      }

      onClearPendingPolymarketLoad();
      return;
    }

    if (inspectedMatch) {
      userPickedMatchRef.current = true;
      applyProMatchToDraft(inspectedMatch);
      onClearInspectedMatch();
      return;
    }

    // Prefer an active live pro lobby over a completed historical match on initial load
    if (!userPickedMatchRef.current && liveMatches.length > 0 && loadedLiveMatchId !== liveMatches[0].match_id) {
      userPickedMatchRef.current = true;
      applyLiveMatchToDraft(liveMatches[0]);
      return;
    }

    if (
      !userPickedMatchRef.current &&
      !loadedLiveMatchId &&
      radiantTeamId === null &&
      direTeamId === null &&
      archiveMatches.length > 0
    ) {
      applyProMatchToDraft(archiveMatches[0]);
    }
  }, [archiveMatches, liveMatches, inspectedMatch, pendingLiveLoad, pendingPolymarketLoad]);

  // Keep currently loaded live match heroes, clock, and live Polymarket odds synced silently every 10s
  // without causing unnecessary re-renders or layout shifts when nothing changed
  useEffect(() => {
    if (!loadedLiveMatchId || liveMatches.length === 0) return;
    const updated = liveMatches.find((lm) => lm.match_id === loadedLiveMatchId);
    if (!updated) return;

    if (updated.radiant_team_id && updated.radiant_team_id !== radiantTeamId) {
      setRadiantTeamId(updated.radiant_team_id);
    }
    if (updated.dire_team_id && updated.dire_team_id !== direTeamId) {
      setDireTeamId(updated.dire_team_id);
    }

    const radP = updated.players.filter((p) => p.team === 0).slice(0, 5);
    const direP = updated.players.filter((p) => p.team === 1).slice(0, 5);
    const nextRadSlots: PlayerSlotAssignment[] = Array.from({ length: 5 }, (_, idx) => ({
      accountId: radP[idx]?.account_id ?? null,
      playerName: radP[idx]?.name ?? `Player ${idx + 1}`,
      heroId: radP[idx]?.hero_id || null,
    }));
    const nextDireSlots: PlayerSlotAssignment[] = Array.from({ length: 5 }, (_, idx) => ({
      accountId: direP[idx]?.account_id ?? null,
      playerName: direP[idx]?.name ?? `Player ${idx + 1}`,
      heroId: direP[idx]?.hero_id || null,
    }));

    setRadiantSlots((prev) =>
      slotsSignature(prev) === slotsSignature(nextRadSlots) ? prev : nextRadSlots
    );
    setDireSlots((prev) =>
      slotsSignature(prev) === slotsSignature(nextDireSlots) ? prev : nextDireSlots
    );

    const matched =
      polymarketEvents.length > 0
        ? findMatchingPolymarketEvent(
            updated.radiant_name,
            updated.dire_name,
            polymarketEvents,
            'map',
            updated.map_number
          )
        : null;
    if (matched) {
      const rP = matched.swapped ? matched.market.prices[1] : matched.market.prices[0];
      const dP = matched.swapped ? matched.market.prices[0] : matched.market.prices[1];
      const nextRadCents = (rP * 100).toFixed(1);
      const nextDireCents = (dP * 100).toFixed(1);
      setRadCentsInput((prev) => (prev === nextRadCents ? prev : nextRadCents));
      setDireCentsInput((prev) => (prev === nextDireCents ? prev : nextDireCents));
      setOddsMarketType((prev) =>
        prev === matched.market.marketType ? prev : matched.market.marketType
      );
      setActivePolyMeta((prev) => {
        if (
          prev &&
          prev.eventTitle === matched.event.title &&
          prev.marketLabel === matched.market.label &&
          prev.liquidity === matched.market.liquidity &&
          prev.volume === matched.market.volume
        ) {
          return prev;
        }
        return {
          eventTitle: matched.event.title,
          marketLabel: matched.market.label,
          liquidity: matched.market.liquidity,
          volume: matched.market.volume,
          source: 'polymarket',
        };
      });
    }

    const pickedCount = updated.players.filter((p) => p.hero_id > 0).length;
    const nextLabel = `${updated.source ?? 'Live'}${updated.map_number ? ` · Game ${updated.map_number}` : ''}${
      matched ? ` · ${matched.market.label}` : ''
    }`;
    const nextDetail = `${updated.radiant_name} vs ${updated.dire_name} · ${
      updated.game_time <= 0
        ? `Live Draft (${pickedCount}/10 heroes)`
        : `${Math.floor(updated.game_time / 60)}:${String(updated.game_time % 60).padStart(2, '0')} in-game · Score ${updated.radiant_score}-${updated.dire_score}`
    }`;
    setLiveBannerMeta((prev) =>
      prev && prev.label === nextLabel && prev.detail === nextDetail
        ? prev
        : { label: nextLabel, detail: nextDetail }
    );
  }, [liveMatches, polymarketEvents, loadedLiveMatchId]);

  // Fetch team profiles & Head-to-Head whenever teams change
  useEffect(() => {
    let cancelled = false;
    setSyncingTeam(true);

    const tasks: Promise<void>[] = [];
    if (radiantTeamId) {
      tasks.push(
        fetchTeamProfile(radiantTeamId)
          .then((prof) => {
            if (!cancelled) setRadiantProfile(prof);
          })
          .catch(() => {
            if (!cancelled) setRadiantProfile(null);
          })
      );
    } else {
      setRadiantProfile(null);
    }

    if (direTeamId) {
      tasks.push(
        fetchTeamProfile(direTeamId)
          .then((prof) => {
            if (!cancelled) setDireProfile(prof);
          })
          .catch(() => {
            if (!cancelled) setDireProfile(null);
          })
      );
    } else {
      setDireProfile(null);
    }

    if (radiantTeamId && direTeamId && radiantTeamId !== direTeamId) {
      tasks.push(
        fetchHeadToHead(radiantTeamId, direTeamId)
          .then((h2h) => {
            if (!cancelled) setHeadToHead(h2h);
          })
          .catch(() => {
            if (!cancelled) setHeadToHead(null);
          })
      );
    } else {
      setHeadToHead(null);
    }

    Promise.all(tasks).finally(() => {
      if (!cancelled) setSyncingTeam(false);
    });

    return () => {
      cancelled = true;
    };
  }, [radiantTeamId, direTeamId]);

  // Fetch live OpenDota hero history for all 10 active players in 1 single batched API call
  const activeAccountIdsKey = useMemo(() => {
    const ids = [...radiantSlots, ...direSlots]
      .map((s) => s.accountId)
      .filter((id): id is number => id !== null && id > 0);
    return Array.from(new Set(ids)).sort((a, b) => a - b).join(',');
  }, [radiantSlots, direSlots]);

  useEffect(() => {
    if (!activeAccountIdsKey) return;
    const ids = activeAccountIdsKey
      .split(',')
      .map(Number)
      .filter((id) => id > 0 && !livePlayerPerf[id]);
    if (ids.length === 0) return;

    let cancelled = false;
    setSyncingPlayers(true);

    fetchPlayersBatchPerformance(ids)
      .then((batched) => {
        if (cancelled) return;
        setLivePlayerPerf((prev) => ({ ...prev, ...batched }));
      })
      .catch(() => {
        // SeasonKnowledgeBase player histories serve as seamless fallback
      })
      .finally(() => {
        if (!cancelled) setSyncingPlayers(false);
      });

    return () => {
      cancelled = true;
    };
  }, [activeAccountIdsKey]);

  // Fetch global OpenDota hero counter matchup matrices for Radiant's drafted heroes (thousands of real games per pair)
  const radiantHeroIdsKey = useMemo(() => {
    const ids = radiantSlots
      .map((s) => s.heroId)
      .filter((id): id is number => id !== null && id > 0);
    return Array.from(new Set(ids)).sort((a, b) => a - b).join(',');
  }, [radiantSlots]);

  useEffect(() => {
    if (!radiantHeroIdsKey) return;
    const missing = radiantHeroIdsKey
      .split(',')
      .map(Number)
      .filter((id) => id > 0 && !liveHeroMatchups[id]);
    if (missing.length === 0) return;

    let cancelled = false;
    fetchHeroesBatchMatchups(missing)
      .then((batched) => {
        if (cancelled) return;
        setLiveHeroMatchups((prev) => ({ ...prev, ...batched }));
      })
      .catch(() => {
        // Pro match counter matrix serves as automatic fallback
      });

    return () => {
      cancelled = true;
    };
  }, [radiantHeroIdsKey]);

  const handleSelectTeam = async (side: 'radiant' | 'dire', newTeamId: number) => {
    setLoadedMatchMeta(null);
    if (side === 'radiant') {
      setRadiantTeamId(newTeamId);
    } else {
      setDireTeamId(newTeamId);
    }
    // Auto-populate the 5 roster players from OpenDota active roster
    try {
      const profile = await fetchTeamProfile(newTeamId);
      const roster = profile.players.slice(0, 5);
      if (roster.length > 0) {
        const updater = (prev: PlayerSlotAssignment[]) =>
          prev.map((slot, idx) => {
            const member = roster[idx];
            if (!member) return slot;
            return {
              ...slot,
              accountId: member.account_id,
              playerName: member.name,
            };
          });
        if (side === 'radiant') setRadiantSlots(updater);
        else setDireSlots(updater);
      }
    } catch {
      // Keep existing slots if OpenDota profile fetch fails
    }
  };

  const handleSwapSides = () => {
    const prevRadTeam = radiantTeamId;
    const prevRadSlots = radiantSlots;
    const prevRadCents = radCentsInput;
    setRadiantTeamId(direTeamId);
    setDireTeamId(prevRadTeam);
    setRadiantSlots(direSlots);
    setDireSlots(prevRadSlots);
    setRadCentsInput(direCentsInput);
    setDireCentsInput(prevRadCents);
    setLastPickSide((prev) => (prev === 'radiant' ? 'dire' : prev === 'dire' ? 'radiant' : 'unknown'));
    setLoadedMatchMeta(null);
  };

  const handleLookupMatchId = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = matchIdInput.trim();
    if (!/^\d+$/.test(cleaned)) {
      setMatchLookupError('Enter a numeric OpenDota Match ID.');
      return;
    }
    setMatchLookupError(null);
    setLoadingMatchLookup(true);
    try {
      const match = await fetchMatchById(Number(cleaned));
      applyProMatchToDraft(match);
      setMatchIdInput('');
    } catch (err) {
      setMatchLookupError(err instanceof Error ? err.message : 'Unable to load match.');
    } finally {
      setLoadingMatchLookup(false);
    }
  };

  const takenHeroIds = useMemo(() => {
    const s = new Set<number>();
    for (const slot of [...radiantSlots, ...direSlots]) {
      if (slot.heroId) s.add(slot.heroId);
    }
    return s;
  }, [radiantSlots, direSlots]);

  const sampleById = useMemo(() => {
    const map = new Map<number, TrainingSample>();
    for (const s of samples) map.set(s.match_id, s);
    return map;
  }, [samples]);

  // Run live neural network inference whenever any team, player, hero, or model changes.
  // For completed archived matches (loadedMatchMeta), use the strictly pre-match chronological
  // feature vector from `samples` so the finished match's own outcome never leaks into its prediction.
  const inferenceBundle = useMemo<{
    prediction: LivePredictionResult;
    draftResidualLogit: number;
  } | null>(() => {
    if (!kb) return null;
    const built = buildLiveMatchFeatures(
      {
        radiantTeamId,
        direTeamId,
        radiantProfile,
        direProfile,
        headToHead,
        radiantSlots,
        direSlots,
        livePlayerPerf,
        liveHeroMatchups,
        lastPickSide,
        lastPickHeroId,
      },
      kb
    );
    const archiveSample = loadedMatchMeta ? sampleById.get(loadedMatchMeta.matchId) ?? null : null;
    const featureVec = archiveSample ? archiveSample.features : built.featureVector;
    const featureObj = archiveSample ? archiveSample.rawFeatureMap : built.featureMap;
    const ratingUncertainty = archiveSample
      ? archiveSample.ratingUncertainty
      : built.ratingUncertainty;

    const { radiantWinProb, detail, attributions } = neuralNet.explainPrediction(
      featureVec,
      featureObj
    );
    const edge = Math.abs(radiantWinProb - 0.5);
    const confidence: LivePredictionResult['confidence'] =
      edge >= 0.14 && detail.ensembleStd < 0.055
        ? 'High'
        : edge >= 0.06 && detail.ensembleStd < 0.075
        ? 'Moderate'
        : 'Low';

    return {
      draftResidualLogit: detail.draftResidualLogit,
      prediction: {
        radiantWinProb,
        direWinProb: 1 - radiantWinProb,
        logisticProb: detail.logisticProb,
        gbdtProb: detail.gbdtProb,
        neuralProb: detail.neuralProb,
        ensembleStd: detail.ensembleStd,
        ratingUncertainty,
        confidence,
        features: featureObj,
        attributions,
        radiantSynergyPairs: built.radiantSynergyPairs,
        direSynergyPairs: built.direSynergyPairs,
        topCounters: built.topCounters,
        playerEvaluations: built.playerEvaluations,
        teamSummary: built.teamSummary,
      },
    };
  }, [
    kb,
    loadedMatchMeta,
    sampleById,
    radiantTeamId,
    direTeamId,
    radiantProfile,
    direProfile,
    headToHead,
    radiantSlots,
    direSlots,
    livePlayerPerf,
    liveHeroMatchups,
    lastPickSide,
    lastPickHeroId,
    neuralNet,
    modelVersion,
  ]);

  const prediction = inferenceBundle?.prediction ?? null;
  const draftResidualLogit = inferenceBundle?.draftResidualLogit ?? 0;

  const activeLiveMatch = useMemo(
    () => (loadedLiveMatchId ? liveMatches.find((lm) => lm.match_id === loadedLiveMatchId) ?? null : null),
    [loadedLiveMatchId, liveMatches]
  );

  const radiantTeam = radiantTeamId ? teamMap.get(radiantTeamId) : null;
  const direTeam = direTeamId ? teamMap.get(direTeamId) : null;

  // Auto-link LIVE Polymarket odds only when NOT viewing a completed archived match
  // (prevents a finished Game 1 from pulling live Game 2/3 odds of the same series)
  const matchedPolymarket = useMemo(() => {
    if (loadedMatchMeta) return null;
    const rName = radiantTeam?.name || activeLiveMatch?.radiant_name;
    const dName = direTeam?.name || activeLiveMatch?.dire_name;
    if (!rName || !dName || polymarketEvents.length === 0) return null;
    return findMatchingPolymarketEvent(
      rName,
      dName,
      polymarketEvents,
      'map',
      activeLiveMatch?.map_number
    );
  }, [loadedMatchMeta, radiantTeam, direTeam, activeLiveMatch, polymarketEvents]);

  useEffect(() => {
    if (manualOddsTouched || loadedMatchMeta) return;
    if (matchedPolymarket) {
      const rP = matchedPolymarket.swapped
        ? matchedPolymarket.market.prices[1]
        : matchedPolymarket.market.prices[0];
      const dP = matchedPolymarket.swapped
        ? matchedPolymarket.market.prices[0]
        : matchedPolymarket.market.prices[1];
      setRadCentsInput((rP * 100).toFixed(1));
      setDireCentsInput((dP * 100).toFixed(1));
      setOddsMarketType(matchedPolymarket.market.marketType);
      setActivePolyMeta({
        eventTitle: matchedPolymarket.event.title,
        marketLabel: matchedPolymarket.market.label,
        liquidity: matchedPolymarket.market.liquidity,
        volume: matchedPolymarket.market.volume,
        source: 'polymarket',
      });
    } else {
      setActivePolyMeta(null);
    }
  }, [matchedPolymarket, manualOddsTouched, loadedMatchMeta]);

  // For completed archived matches, pull that exact map's historical 0:00 Horn Polymarket CLOB price
  // so inspecting a finished match matches the Bankroll Backtest 1:1 instead of live Game 2/3 odds.
  useEffect(() => {
    if (!loadedMatchMeta || manualOddsTouched) return;
    let cancelled = false;
    const targetMatch = loadedMatchMeta.match;
    // Include nearby maps of the same team pair within 4h so Game 1/2/3 numbering matches the backtest
    const pairMatches = matches.filter((m) => {
      const samePair =
        (m.radiant_team_id === targetMatch.radiant_team_id &&
          m.dire_team_id === targetMatch.dire_team_id) ||
        (m.radiant_team_id === targetMatch.dire_team_id &&
          m.dire_team_id === targetMatch.radiant_team_id);
      return samePair && Math.abs(m.start_time - targetMatch.start_time) <= 6 * 3600;
    });
    const reqList = pairMatches.some((m) => m.match_id === targetMatch.match_id)
      ? pairMatches
      : [targetMatch];

    fetchPolymarketBacktestPrices(reqList)
      .then((res) => {
        if (cancelled) return;
        const rec = res.prices?.[targetMatch.match_id];
        const midRad = rec?.postDraftRadMid ?? rec?.preDraftRadMid ?? null;
        if (midRad !== null) {
          setRadCentsInput((midRad * 100).toFixed(1));
          setDireCentsInput(((1 - midRad) * 100).toFixed(1));
          setOddsMarketType('map');
          setActivePolyMeta({
            eventTitle: rec.marketQuestion,
            marketLabel: `Historical 0:00 Horn (G${rec.gameNum})`,
            liquidity: 0,
            volume: 0,
            source: 'polymarket',
          });
        } else {
          setActivePolyMeta(null);
        }
      })
      .catch(() => {
        if (!cancelled) setActivePolyMeta(null);
      });

    return () => {
      cancelled = true;
    };
  }, [loadedMatchMeta, manualOddsTouched, matches]);

  const parsedRadPrice = useMemo(() => {
    const n = Number(radCentsInput);
    return Number.isFinite(n) && n >= 1 && n <= 99 ? n / 100 : 0.5;
  }, [radCentsInput]);

  const parsedDirePrice = useMemo(() => {
    const n = Number(direCentsInput);
    return Number.isFinite(n) && n >= 1 && n <= 99 ? n / 100 : 0.5;
  }, [direCentsInput]);

  const draftedCount = useMemo(
    () =>
      radiantSlots.filter((s) => s.heroId !== null).length +
      direSlots.filter((s) => s.heroId !== null).length,
    [radiantSlots, direSlots]
  );

  // Immediately pull fresh Polymarket odds the moment a 10/10 draft locks in
  useEffect(() => {
    if (!activeLiveMatch || draftedCount < 10 || activeLiveMatch.game_time > 120) return;
    const key = `${activeLiveMatch.match_id}:10`;
    if (lastDraftRefreshKeyRef.current === key) return;
    lastDraftRefreshKeyRef.current = key;
    onSilentRefreshOdds();
  }, [activeLiveMatch, draftedCount, onSilentRefreshOdds]);

  // Strictly match the Bankroll Backtest rules: 0:00 Post-Draft Power-Devig + Shrunk Residual + σ-Kelly
  const bettingEval = useMemo(() => {
    const pRad = prediction?.radiantWinProb ?? 0.5;
    const radAsk = Math.min(0.99, Math.max(0.01, parsedRadPrice + 0.01));
    const direAsk = Math.min(0.99, Math.max(0.01, parsedDirePrice + 0.01));
    return evaluatePolymarketOdds(
      pRad,
      radAsk,
      direAsk,
      oddsMarketType,
      DEFAULT_RISK_SETTINGS,
      oddsMarketType === 'map' && draftedCount === 10 ? draftResidualLogit : null,
      prediction?.ensembleStd ?? 0.025,
      prediction?.ratingUncertainty ?? 0.25
    );
  }, [
    prediction,
    draftResidualLogit,
    draftedCount,
    parsedRadPrice,
    parsedDirePrice,
    oddsMarketType,
  ]);

  // Record the exact game-start call while the active match is within 0..120s with 10/10 heroes + Polymarket map line
  useEffect(() => {
    if (
      !activeLiveMatch ||
      activeLiveMatch.game_time > 120 ||
      draftedCount < 10 ||
      !prediction ||
      !activePolyMeta ||
      oddsMarketType !== 'map'
    ) {
      return;
    }

    const isBuyRad = bettingEval.recommendation === 'Buy Radiant';
    const isBuyDire = bettingEval.recommendation === 'Buy Dire';
    const shouldBet = isBuyRad || isBuyDire;
    const radName = radiantTeam?.name || activeLiveMatch.radiant_name || 'Radiant';
    const direName = direTeam?.name || activeLiveMatch.dire_name || 'Dire';
    const bestSide = isBuyRad
      ? bettingEval.radiant
      : isBuyDire
      ? bettingEval.dire
      : bettingEval.radiant.evPct >= bettingEval.dire.evPct
      ? bettingEval.radiant
      : bettingEval.dire;
    const bestSideName = isBuyRad
      ? radName
      : isBuyDire
      ? direName
      : bettingEval.radiant.evPct >= bettingEval.dire.evPct
      ? radName
      : direName;

    let reason = '';
    if (shouldBet) {
      reason = `Positive post-draft edge (+${bestSide.evPct.toFixed(1)}% EV)`;
    } else if (bestSide.evPct <= 0) {
      reason = 'No positive edge on either side';
    } else if (bestSide.blockedReason) {
      reason = bestSide.blockedReason;
    } else {
      reason = `Best EV +${bestSide.evPct.toFixed(1)}% (< +${DEFAULT_RISK_SETTINGS.minEvPct}% min)`;
    }

    const nextSnap: GameStartSnapshot = {
      matchId: activeLiveMatch.match_id,
      capturedAt: Date.now(),
      gameTimeSec: Math.max(0, activeLiveMatch.game_time),
      action: shouldBet ? 'PLACE BET' : 'LEAVE IT',
      sideName: bestSideName,
      marketLabel: activePolyMeta.marketLabel,
      askPriceCents: bestSide.marketPrice * 100,
      modelProbPct: bestSide.modelProb * 100,
      evPct: bestSide.evPct,
      quarterKellyPct: shouldBet ? bestSide.quarterKellyPct : 0,
      reason,
      detailed: true,
    };

    setGameStartSnapshots((prev) => {
      const existing = prev[activeLiveMatch.match_id];
      if (
        existing &&
        existing.detailed &&
        existing.action === nextSnap.action &&
        existing.sideName === nextSnap.sideName &&
        Math.abs(existing.askPriceCents - nextSnap.askPriceCents) < 0.05 &&
        Math.abs(existing.evPct - nextSnap.evPct) < 0.05 &&
        Math.abs(existing.quarterKellyPct - nextSnap.quarterKellyPct) < 0.01
      ) {
        return prev;
      }
      const updated = { ...prev, [activeLiveMatch.match_id]: nextSnap };
      saveSnapshots(updated);
      return updated;
    });
  }, [
    activeLiveMatch,
    draftedCount,
    prediction,
    activePolyMeta,
    oddsMarketType,
    bettingEval,
    radiantTeam,
    direTeam,
  ]);

  // Also capture game-start snapshots in the background for OTHER live matches while the app is open
  useEffect(() => {
    if (!kb || liveMatches.length === 0 || polymarketEvents.length === 0) return;

    let changed = false;
    const additions: Record<string, GameStartSnapshot> = {};

    for (const lm of liveMatches) {
      if (lm.match_id === loadedLiveMatchId) continue;
      if (lm.game_time > 120) continue;
      const picked = lm.players.filter((p) => p.hero_id > 0).length;
      if (picked < 10) continue;
      const existing = gameStartSnapshots[lm.match_id];
      if (existing?.detailed) continue;

      const matched = findMatchingPolymarketEvent(
        lm.radiant_name,
        lm.dire_name,
        polymarketEvents,
        'map',
        lm.map_number
      );
      if (!matched || matched.market.marketType !== 'map') continue;

      const radP = lm.players.filter((p) => p.team === 0).slice(0, 5);
      const direP = lm.players.filter((p) => p.team === 1).slice(0, 5);
      const rSlots: PlayerSlotAssignment[] = Array.from({ length: 5 }, (_, idx) => ({
        accountId: radP[idx]?.account_id ?? null,
        playerName: radP[idx]?.name ?? `Player ${idx + 1}`,
        heroId: radP[idx]?.hero_id || null,
      }));
      const dSlots: PlayerSlotAssignment[] = Array.from({ length: 5 }, (_, idx) => ({
        accountId: direP[idx]?.account_id ?? null,
        playerName: direP[idx]?.name ?? `Player ${idx + 1}`,
        heroId: direP[idx]?.hero_id || null,
      }));

      const built = buildLiveMatchFeatures(
        {
          radiantTeamId: lm.radiant_team_id || null,
          direTeamId: lm.dire_team_id || null,
          radiantProfile: null,
          direProfile: null,
          headToHead: null,
          radiantSlots: rSlots,
          direSlots: dSlots,
          livePlayerPerf,
          liveHeroMatchups,
        },
        kb
      );
      const detail = neuralNet.predictDetail(built.featureVector);
      const rMid = matched.swapped ? matched.market.prices[1] : matched.market.prices[0];
      const dMid = matched.swapped ? matched.market.prices[0] : matched.market.prices[1];
      const evalRes = evaluatePolymarketOdds(
        detail.radiantProb,
        Math.min(0.99, Math.max(0.01, rMid + 0.01)),
        Math.min(0.99, Math.max(0.01, dMid + 0.01)),
        'map',
        DEFAULT_RISK_SETTINGS,
        detail.draftResidualLogit,
        detail.ensembleStd,
        built.ratingUncertainty
      );

      const isBuyRad = evalRes.recommendation === 'Buy Radiant';
      const isBuyDire = evalRes.recommendation === 'Buy Dire';
      const shouldBet = isBuyRad || isBuyDire;
      const bestSide = isBuyRad
        ? evalRes.radiant
        : isBuyDire
        ? evalRes.dire
        : evalRes.radiant.evPct >= evalRes.dire.evPct
        ? evalRes.radiant
        : evalRes.dire;
      const bestSideName = isBuyRad
        ? lm.radiant_name
        : isBuyDire
        ? lm.dire_name
        : evalRes.radiant.evPct >= evalRes.dire.evPct
        ? lm.radiant_name
        : lm.dire_name;

      let reason = '';
      if (shouldBet) {
        reason = `Positive post-draft edge (+${bestSide.evPct.toFixed(1)}% EV)`;
      } else if (bestSide.evPct <= 0) {
        reason = 'No positive edge on either side';
      } else if (bestSide.blockedReason) {
        reason = bestSide.blockedReason;
      } else {
        reason = `Best EV +${bestSide.evPct.toFixed(1)}% (< +${DEFAULT_RISK_SETTINGS.minEvPct}% min)`;
      }

      const snap: GameStartSnapshot = {
        matchId: lm.match_id,
        capturedAt: Date.now(),
        gameTimeSec: Math.max(0, lm.game_time),
        action: shouldBet ? 'PLACE BET' : 'LEAVE IT',
        sideName: bestSideName,
        marketLabel: matched.market.label,
        askPriceCents: bestSide.marketPrice * 100,
        modelProbPct: bestSide.modelProb * 100,
        evPct: bestSide.evPct,
        quarterKellyPct: shouldBet ? bestSide.quarterKellyPct : 0,
        reason,
        detailed: false,
      };

      if (
        !existing ||
        existing.action !== snap.action ||
        Math.abs(existing.askPriceCents - snap.askPriceCents) >= 0.1 ||
        Math.abs(existing.evPct - snap.evPct) >= 0.1
      ) {
        additions[lm.match_id] = snap;
        changed = true;
      }
    }

    if (changed) {
      setGameStartSnapshots((prev) => {
        const merged = { ...prev, ...additions };
        saveSnapshots(merged);
        return merged;
      });
    }
  }, [kb, liveMatches, polymarketEvents, loadedLiveMatchId, neuralNet, modelVersion]);

  const effectiveRadProb = prediction?.radiantWinProb ?? 0.5;
  const radPct = effectiveRadProb * 100;
  const direPct = (1 - effectiveRadProb) * 100;

  const evalBySideSlot = (side: 'radiant' | 'dire', idx: number) =>
    prediction?.playerEvaluations.find((e) => e.side === side && e.slotIndex === idx);

  const renderTeamDraftColumn = (
    side: 'radiant' | 'dire',
    teamId: number | null,
    team: ProTeam | null | undefined,
    profile: TeamProfileResponse | null,
    slots: PlayerSlotAssignment[],
    setSlots: React.Dispatch<React.SetStateAction<PlayerSlotAssignment[]>>
  ) => {
    const isRad = side === 'radiant';
    const sideLabel = isRad ? 'Radiant' : 'Dire';
    const rosterOptions = profile?.players ?? [];

    return (
      <section className="bg-[#111827] border border-slate-800 rounded-lg p-5 space-y-4">
        {/* Team Header & Selector */}
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0 flex-1">
            <TeamLogo team={team} fallbackName={sideLabel} size="md" />
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs">
                <span className={`font-semibold ${isRad ? 'text-emerald-400' : 'text-red-400'}`}>
                  {sideLabel}
                </span>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span className="font-mono tabular-nums text-slate-400">
                  Glicko {Math.round(isRad ? prediction?.teamSummary.radiantElo ?? 1200 : prediction?.teamSummary.direElo ?? 1200)} (±{Math.round(isRad ? prediction?.teamSummary.radiantRd ?? 220 : prediction?.teamSummary.direRd ?? 220)})
                </span>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span className="font-mono tabular-nums text-slate-400">
                  Form {((isRad ? prediction?.teamSummary.radiantSeasonWinRate ?? 0.5 : prediction?.teamSummary.direSeasonWinRate ?? 0.5) * 100).toFixed(1)}%
                </span>
              </div>
              {(() => {
                const split = isRad
                  ? prediction?.teamSummary.radiantSideSplit
                  : prediction?.teamSummary.direSideSplit;
                if (!split || (split.radiantGames === 0 && split.direGames === 0)) return null;
                const radStr =
                  split.radiantGames > 0
                    ? `${(split.radiantWinRate * 100).toFixed(0)}% (${split.radiantWins}–${split.radiantGames - split.radiantWins})`
                    : '—';
                const direStr =
                  split.direGames > 0
                    ? `${(split.direWinRate * 100).toFixed(0)}% (${split.direWins}–${split.direGames - split.direWins})`
                    : '—';
                return (
                  <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] font-mono tabular-nums text-slate-400">
                    <span className={isRad ? 'text-emerald-300 font-semibold' : 'text-slate-400'}>
                      Rad {radStr}
                    </span>
                    <span aria-hidden="true" className="text-slate-600">·</span>
                    <span className={!isRad ? 'text-red-300 font-semibold' : 'text-slate-400'}>
                      Dire {direStr}
                    </span>
                  </div>
                );
              })()}
              <select
                aria-label={`Select ${sideLabel} team`}
                value={teamId ?? ''}
                onChange={(e) => {
                  const id = Number(e.target.value);
                  if (id > 0) handleSelectTeam(side, id);
                }}
                className="mt-1.5 w-full px-3 py-1.5 text-sm font-medium bg-[#0B0F17] border border-slate-700 rounded-md text-slate-100 focus:outline-none focus:border-amber-500"
              >
                <option value="" disabled>
                  Select pro team...
                </option>
                {teams.map((t) => (
                  <option key={t.team_id} value={t.team_id}>
                    {t.name} ({Math.round(t.rating)} Elo · {t.wins}W-{t.losses}L)
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        {/* 5 Player + Hero Draft Slots */}
        <div className="divide-y divide-slate-800/80 border-t border-slate-800">
          {slots.map((slot, idx) => {
            const hero = slot.heroId ? heroMap.get(slot.heroId) : undefined;
            const slotEval = evalBySideSlot(side, idx);

            return (
              <div key={idx} className="py-3 flex items-center gap-3">
                {/* Hero Picker Trigger */}
                <button
                  type="button"
                  onClick={() => setPickerTarget({ side, slotIdx: idx })}
                  className="group flex items-center gap-2.5 p-1.5 rounded-md bg-[#0B0F17] border border-slate-800 hover:border-amber-500/70 transition-colors shrink-0 w-44 text-left"
                >
                  <HeroAvatar hero={hero} size="md" />
                  <div className="min-w-0 flex-1">
                    <div className="text-xs font-medium text-slate-100 truncate group-hover:text-amber-300">
                      {hero ? hero.localized_name : 'Pick Hero'}
                    </div>
                    <div className="text-[11px] font-mono tabular-nums text-slate-500">
                      {hero
                        ? `${((kb?.heroWinRates.get(hero.id) ?? (hero.pro_pick > 0 ? hero.pro_win / hero.pro_pick : 0.5)) * 100).toFixed(1)}% patch WR`
                        : ROLE_LABELS[idx].split(' · ')[0]}
                    </div>
                  </div>
                </button>

                {/* Player Assignment Selector */}
                <div className="min-w-0 flex-1">
                  {rosterOptions.length > 0 ? (
                    <select
                      aria-label={`${sideLabel} ${ROLE_LABELS[idx]} player`}
                      value={slot.accountId ?? ''}
                      onChange={(e) => {
                        const accId = Number(e.target.value);
                        const found = rosterOptions.find((r) => r.account_id === accId);
                        setLoadedMatchMeta(null);
                        setSlots((prev) =>
                          prev.map((s, i) =>
                            i === idx
                              ? {
                                  ...s,
                                  accountId: accId || null,
                                  playerName: found?.name ?? `Player ${idx + 1}`,
                                }
                              : s
                          )
                        );
                      }}
                      className="w-full px-2.5 py-1.5 text-xs bg-[#0B0F17] border border-slate-800 rounded text-slate-200 focus:outline-none focus:border-amber-500"
                    >
                      {slot.accountId &&
                        !rosterOptions.some((r) => r.account_id === slot.accountId) && (
                          <option value={slot.accountId}>{slot.playerName} (Match Roster)</option>
                        )}
                      <option value="">Unassigned / Average Pro</option>
                      {rosterOptions.map((p) => (
                        <option key={p.account_id} value={p.account_id}>
                          {p.name} {p.is_current_team_member ? '★' : ''} ({p.games_played}g)
                        </option>
                      ))}
                    </select>
                  ) : (
                    <div className="text-xs font-medium text-slate-300 truncate px-1">
                      {slot.playerName}
                    </div>
                  )}

                  {/* Individual Player-on-Hero Mastery & De-Confounded Alpha Readout */}
                  <div className="mt-1 px-1 flex items-center justify-between text-[11px] font-mono tabular-nums text-slate-400">
                    <span>
                      Hero WR:{' '}
                      <strong
                        className={
                          (slotEval?.heroWinRate ?? 0.5) >= 0.54
                            ? 'text-emerald-400'
                            : (slotEval?.heroWinRate ?? 0.5) <= 0.46
                            ? 'text-red-400'
                            : 'text-slate-200'
                        }
                      >
                        {((slotEval?.heroWinRate ?? 0.5) * 100).toFixed(1)}%
                      </strong>{' '}
                      ({slotEval?.heroGames ?? 0}g)
                    </span>
                    <span
                      className={
                        (slotEval?.heroAlpha ?? 0) >= 0.025
                          ? 'text-emerald-400'
                          : (slotEval?.heroAlpha ?? 0) <= -0.025
                          ? 'text-red-400'
                          : 'text-slate-500'
                      }
                    >
                      α {(slotEval?.heroAlpha ?? 0) >= 0 ? '+' : ''}
                      {((slotEval?.heroAlpha ?? 0) * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>
    );
  };

  return (
    <div className="space-y-6">
      {/* Fast Live Draft & Match Quick-Selector (Hawk.live + OpenDota, auto-syncs every 10s) */}
      {liveMatches.length > 0 && (
        <div className="bg-[#111827] border border-emerald-500/35 rounded-lg px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5 min-w-0">
            <span className="text-xs font-semibold text-emerald-400 whitespace-nowrap">
              Live Drafts (10s Auto-Sync):
            </span>
            {liveMatches.slice(0, 5).map((lm) => {
              const isSelected = loadedLiveMatchId === lm.match_id;
              const pickedCount = lm.players.filter((p) => p.hero_id > 0).length;
              const clock =
                lm.game_time <= 0
                  ? `Draft ${pickedCount}/10`
                  : `${Math.floor(lm.game_time / 60)}:${String(lm.game_time % 60).padStart(2, '0')}`;
              const matchedPoly = findMatchingPolymarketEvent(
                lm.radiant_name,
                lm.dire_name,
                polymarketEvents,
                'map',
                lm.map_number
              );
              return (
                <button
                  key={lm.match_id}
                  type="button"
                  onClick={() => {
                    userPickedMatchRef.current = true;
                    applyLiveMatchToDraft(lm);
                  }}
                  className={`inline-flex items-center gap-2 px-3 py-1.5 text-xs rounded-md border transition-colors whitespace-nowrap ${
                    isSelected
                      ? 'bg-emerald-500/15 border-emerald-400/60 text-emerald-200 font-semibold'
                      : 'bg-[#0B0F17] border-slate-700 text-slate-200 hover:border-emerald-500/50 hover:text-emerald-200'
                  }`}
                >
                  <span>
                    {lm.radiant_name} vs {lm.dire_name}
                  </span>
                  <span className="font-mono tabular-nums text-[11px] text-slate-400">
                    {lm.map_number ? `G${lm.map_number} · ` : ''}
                    {clock}
                    {matchedPoly ? ` · ${matchedPoly.market.label}` : ''}
                    {lm.source ? ` · ${lm.source}` : ''}
                  </span>
                </button>
              );
            })}
          </div>
          <button
            type="button"
            disabled={loadingLive}
            onClick={onRefreshLive}
            className="inline-flex items-center justify-center gap-1.5 w-24 py-1.5 text-xs text-slate-300 hover:text-slate-100 bg-[#0B0F17] border border-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            <RefreshCw className={`w-3 h-3 shrink-0 ${loadingLive ? 'animate-spin' : ''}`} />
            <span>{loadingLive ? 'Syncing' : 'Sync Now'}</span>
          </button>
        </div>
      )}

      {/* Match Loader Bar: Quick Recent Pro Match or OpenDota Match ID Lookup */}
      <div className="bg-[#111827] border border-slate-800 rounded-lg p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3 flex-1">
          <label className="text-xs font-medium text-slate-400 whitespace-nowrap shrink-0">
            Load Pro Match:
          </label>
          <select
            aria-label="Load live or recent pro match into predictor"
            value={
              loadedLiveMatchId
                ? `live:${loadedLiveMatchId}`
                : loadedMatchMeta?.matchId
                ? `hist:${loadedMatchMeta.matchId}`
                : ''
            }
            onChange={(e) => {
              const val = e.target.value;
              userPickedMatchRef.current = true;
              if (val.startsWith('live:')) {
                const liveId = val.slice(5);
                const foundLive = liveMatches.find((lm) => lm.match_id === liveId);
                if (foundLive) applyLiveMatchToDraft(foundLive);
                return;
              }
              if (val.startsWith('hist:')) {
                const id = Number(val.slice(5));
                const found = matches.find((m) => m.match_id === id);
                if (found) applyProMatchToDraft(found);
              }
            }}
            className="flex-1 min-w-[220px] max-w-md px-3 py-1.5 text-xs bg-[#0B0F17] border border-slate-700 rounded-md text-slate-200 focus:outline-none focus:border-amber-500"
          >
            <option value="">Custom Matchup / Draft</option>
            {liveMatches.length > 0 && (
              <optgroup label="Live Now (Hawk.live & OpenDota)">
                {liveMatches.map((lm) => {
                  const clock =
                    lm.game_time <= 0
                      ? 'Draft'
                      : `${Math.floor(lm.game_time / 60)}:${String(lm.game_time % 60).padStart(2, '0')}`;
                  const pickedCount = lm.players.filter((p) => p.hero_id > 0).length;
                  return (
                    <option key={`live-${lm.match_id}`} value={`live:${lm.match_id}`}>
                      LIVE · {lm.radiant_name} vs {lm.dire_name} ({lm.map_number ? `G${lm.map_number} · ` : ''}{clock} · {pickedCount}/10 heroes · {lm.source ?? 'Live'})
                    </option>
                  );
                })}
              </optgroup>
            )}
            {archiveMatches.length > 0 && (
              <optgroup label="Completed Pro Matches (Polymarket)">
                {archiveMatches.slice(0, 40).map((m) => (
                  <option key={m.match_id} value={`hist:${m.match_id}`}>
                    Finished · {m.radiant_name} vs {m.dire_name} · {m.league_name} (#{m.match_id})
                  </option>
                ))}
              </optgroup>
            )}
          </select>

          <select
            aria-label="Last pick side (Pick 10)"
            value={lastPickSide}
            onChange={(e) => {
              setLastPickSide(e.target.value as 'radiant' | 'dire' | 'unknown');
              setLastPickHeroId(null);
            }}
            className="px-2.5 py-1.5 text-xs font-mono bg-[#0B0F17] border border-slate-700 rounded-md text-slate-200 focus:outline-none focus:border-amber-500 whitespace-nowrap shrink-0"
          >
            <option value="unknown">Pick 10: Unknown</option>
            <option value="radiant">Pick 10: Radiant</option>
            <option value="dire">Pick 10: Dire</option>
          </select>

          <button
            type="button"
            onClick={handleSwapSides}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            <ArrowLeftRight className="w-3.5 h-3.5" />
            <span>Swap Sides</span>
          </button>

          <button
            type="button"
            onClick={() => {
              userPickedMatchRef.current = true;
              setRadiantSlots((prev) => prev.map((s) => ({ ...s, heroId: null })));
              setDireSlots((prev) => prev.map((s) => ({ ...s, heroId: null })));
              setLastPickSide('unknown');
              setLastPickHeroId(null);
              setLoadedMatchMeta(null);
              setLoadedLiveMatchId(null);
              setLiveBannerMeta(null);
              setManualOddsTouched(false);
            }}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-amber-300 bg-amber-500/10 hover:bg-amber-500/20 border border-amber-500/30 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            <span>Clear Heroes (Next Map)</span>
          </button>

          <button
            type="button"
            disabled={refreshingMatches}
            onClick={onRefreshMatches}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 border border-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${refreshingMatches ? 'animate-spin' : ''}`} />
            <span>{refreshingMatches ? 'Updating...' : 'Update Recent Matches'}</span>
          </button>
        </div>

        <form onSubmit={handleLookupMatchId} className="flex items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={matchIdInput}
              onChange={(e) => setMatchIdInput(e.target.value)}
              placeholder="OpenDota Match ID..."
              className="w-44 pl-8 pr-2.5 py-1.5 text-xs font-mono bg-[#0B0F17] border border-slate-700 rounded-md text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-500"
            />
          </div>
          <button
            type="submit"
            disabled={loadingMatchLookup}
            className="px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            {loadingMatchLookup ? 'Loading...' : 'Fetch Match'}
          </button>
        </form>
      </div>

      {matchLookupError && (
        <div className="px-4 py-2.5 text-xs text-red-300 bg-red-950/40 border border-red-900/60 rounded-md">
          {matchLookupError}
        </div>
      )}

      {/* Focal Anchor: Post-Draft Stacked Ensemble Win Probability Forecast */}
      <section className="bg-[#111827] border border-slate-800 rounded-lg p-6">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
          <div className="flex items-center gap-3">
            <TeamLogo team={radiantTeam} fallbackName="Radiant" size="lg" />
            <div>
              <div className="text-xs text-emerald-400 font-medium">
                Post-Draft Radiant Win Probability
              </div>
              <div className="text-3xl sm:text-4xl font-bold font-mono tabular-nums text-slate-50 mt-0.5">
                {radPct.toFixed(1)}%
              </div>
              <div className="text-xs text-slate-400 mt-0.5">
                {radiantTeam?.name ?? activeLiveMatch?.radiant_name ?? 'Radiant'}
              </div>
            </div>
          </div>

          <div className="text-left md:text-center space-y-1">
            <div className="text-xs text-slate-400">
              Model Confidence: <strong className="text-slate-100">{prediction?.confidence ?? 'Low'}</strong>
              <span className="mx-2 text-slate-600">·</span>
              Uncertainty ±σ:{' '}
              <strong className="font-mono tabular-nums text-slate-100">
                {((prediction?.ensembleStd ?? 0) * 100).toFixed(1)}%
              </strong>
              <span className="mx-2 text-slate-600">·</span>
              Season H2H:{' '}
              <strong className="font-mono tabular-nums text-slate-100">
                {prediction?.teamSummary.h2hRadiantWins ?? 0}–{prediction?.teamSummary.h2hDireWins ?? 0}
              </strong>{' '}
              ({prediction?.teamSummary.h2hMatches ?? 0} maps)
            </div>
            {loadedMatchMeta && (
              <div className="text-xs text-slate-400 font-mono tabular-nums">
                Historical Match #{loadedMatchMeta.matchId} ({loadedMatchMeta.league}) · Actual Winner:{' '}
                <strong
                  className={
                    loadedMatchMeta.actualRadiantWin ? 'text-emerald-400' : 'text-red-400'
                  }
                >
                  {loadedMatchMeta.actualRadiantWin ? 'Radiant' : 'Dire'}
                </strong>
              </div>
            )}
            {(syncingTeam || syncingPlayers) && (
              <div className="inline-flex items-center gap-1.5 text-[11px] text-amber-400">
                <RefreshCw className="w-3 h-3 animate-spin" />
                <span>Syncing live OpenDota team H2H & player hero history...</span>
              </div>
            )}
          </div>

          <div className="flex items-center md:flex-row-reverse gap-3 md:text-right">
            <TeamLogo team={direTeam} fallbackName="Dire" size="lg" />
            <div>
              <div className="text-xs text-red-400 font-medium">
                Post-Draft Dire Win Probability
              </div>
              <div className="text-3xl sm:text-4xl font-bold font-mono tabular-nums text-slate-50 mt-0.5">
                {direPct.toFixed(1)}%
              </div>
              <div className="text-xs text-slate-400 mt-0.5">
                {direTeam?.name ?? activeLiveMatch?.dire_name ?? 'Dire'}
              </div>
            </div>
          </div>
        </div>

        {/* Dual-Side Probability Bar */}
        <div className="mt-5">
          <div className="h-3 w-full rounded bg-slate-800 overflow-hidden flex">
            <div
              className="h-full bg-emerald-500 transition-all duration-300"
              style={{ width: `${Math.max(4, Math.min(96, radPct))}%` }}
            />
            <div className="h-full bg-red-500 transition-all duration-300 flex-1" />
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono tabular-nums text-slate-400 mt-2">
            <span>
              L2 Logistic{' '}
              <strong className="text-slate-200">
                {((prediction?.logisticProb ?? 0.5) * 100).toFixed(1)}%
              </strong>
              <span className="mx-2 text-slate-600">·</span>
              Shallow GBDT{' '}
              <strong className="text-slate-200">
                {((prediction?.gbdtProb ?? 0.5) * 100).toFixed(1)}%
              </strong>
              <span className="mx-2 text-slate-600">·</span>
              Bagged Net{' '}
              <strong className="text-slate-200">
                {((prediction?.neuralProb ?? 0.5) * 100).toFixed(1)}%
              </strong>
            </span>
            <span className="text-slate-500">
              Glicko RD: Rad ±{Math.round(prediction?.teamSummary.radiantRd ?? 220)} · Dire ±
              {Math.round(prediction?.teamSummary.direRd ?? 220)}
            </span>
          </div>

          {/* Current-Patch Map Side Advantage & Team Side Split Summary */}
          {prediction?.teamSummary.mapSideStats && (() => {
            const ms = prediction.teamSummary.mapSideStats;
            const prevPatch = ms.patchBreakdown.length > 1 ? ms.patchBreakdown[1] : null;
            const radWrPct = (ms.currentPatchRadiantWinRate * 100).toFixed(1);
            const direWrPct = ((1 - ms.currentPatchRadiantWinRate) * 100).toFixed(1);
            const sideColor =
              ms.favoredSide === 'Radiant'
                ? 'text-emerald-400'
                : ms.favoredSide === 'Dire'
                ? 'text-red-400'
                : 'text-slate-300';
            const rSplit = prediction.teamSummary.radiantSideSplit;
            const dSplit = prediction.teamSummary.direSideSplit;
            return (
              <div className="mt-3 pt-3 border-t border-slate-800/80 grid grid-cols-1 lg:grid-cols-2 gap-2 text-[11px] font-mono tabular-nums text-slate-400">
                <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
                  <span className="text-slate-500">Patch {ms.currentPatchName} Map Bias:</span>
                  <strong className={sideColor}>
                    {ms.favoredSide === 'Even' ? 'Even' : `${ms.favoredSide} Favored`}
                  </strong>
                  <span className="text-slate-300">
                    Rad {radWrPct}% · Dire {direWrPct}%
                  </span>
                  <span className="text-slate-500">({ms.currentPatchGames} maps)</span>
                  {prevPatch && (
                    <span className="text-slate-500">
                      · Prev {prevPatch.patchName}: {(prevPatch.radiantWinRate * 100).toFixed(1)}% Rad ({prevPatch.games}g)
                    </span>
                  )}
                </div>
                <div className="flex flex-wrap items-center lg:justify-end gap-x-2 gap-y-0.5">
                  <span className="text-slate-500">Assigned-Side WRs:</span>
                  <span className="text-emerald-300">
                    {radiantTeam?.name ?? 'Rad'} on Rad{' '}
                    <strong>
                      {rSplit.radiantGames > 0
                        ? `${(rSplit.radiantWinRate * 100).toFixed(0)}% (${rSplit.radiantWins}–${rSplit.radiantGames - rSplit.radiantWins})`
                        : '—'}
                    </strong>
                  </span>
                  <span className="text-slate-600">·</span>
                  <span className="text-red-300">
                    {direTeam?.name ?? 'Dire'} on Dire{' '}
                    <strong>
                      {dSplit.direGames > 0
                        ? `${(dSplit.direWinRate * 100).toFixed(0)}% (${dSplit.direWins}–${dSplit.direGames - dSplit.direWins})`
                        : '—'}
                    </strong>
                  </span>
                </div>
              </div>
            );
          })()}
        </div>

        {liveBannerMeta && (
          <div className="mt-4 pt-3 border-t border-slate-800 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="text-slate-300">
              <strong className="text-amber-400">{liveBannerMeta.label}</strong>
              <span className="mx-2 text-slate-600">·</span>
              <span>{liveBannerMeta.detail}</span>
            </div>
            <button
              type="button"
              onClick={() => setLiveBannerMeta(null)}
              className="text-xs text-slate-400 hover:text-slate-200"
            >
              Dismiss
            </button>
          </div>
        )}
      </section>

      {/* Plain-English Bet Decision Box (Locked 1-to-1 to Bankroll Backtest Rules) */}
      {(() => {
        const isAlreadyInGame = Boolean(
          activeLiveMatch && draftedCount === 10 && activeLiveMatch.game_time > 120
        );
        const waitingOnDraft = draftedCount < 10;
        const missingOdds = !activePolyMeta;
        const isSeriesOnly = oddsMarketType !== 'map';
        const gameStartSnap = activeLiveMatch
          ? gameStartSnapshots[activeLiveMatch.match_id] ?? null
          : null;

        const isBuyRad =
          !isAlreadyInGame &&
          !waitingOnDraft &&
          !missingOdds &&
          !isSeriesOnly &&
          bettingEval.recommendation === 'Buy Radiant';
        const isBuyDire =
          !isAlreadyInGame &&
          !waitingOnDraft &&
          !missingOdds &&
          !isSeriesOnly &&
          bettingEval.recommendation === 'Buy Dire';
        const shouldBet = isBuyRad || isBuyDire;

        const activeSide = isBuyRad
          ? bettingEval.radiant
          : isBuyDire
          ? bettingEval.dire
          : bettingEval.radiant.evPct >= bettingEval.dire.evPct
          ? bettingEval.radiant
          : bettingEval.dire;
        const pickName = isBuyRad
          ? radiantTeam?.name || activeLiveMatch?.radiant_name || 'Radiant'
          : isBuyDire
          ? direTeam?.name || activeLiveMatch?.dire_name || 'Dire'
          : null;

        const kellyPct = shouldBet ? activeSide.quarterKellyPct : 0;
        const stakeUsd = (bankrollUsd * kellyPct) / 100;
        const potentialProfitUsd =
          shouldBet && activeSide.marketPrice > 0
            ? stakeUsd * (1 / activeSide.marketPrice - 1)
            : 0;

        const liveClockStr = activeLiveMatch
          ? `${Math.floor(activeLiveMatch.game_time / 60)}:${String(
              activeLiveMatch.game_time % 60
            ).padStart(2, '0')}`
          : '';

        let headline = 'Do Not Bet — Leave It';
        let plainReason = '';
        if (isAlreadyInGame) {
          headline = `Leave It — Game Started Over 2 Mins Ago (${liveClockStr})`;
          plainReason =
            'This map is past the 2-minute post-draft window. Only bet right after Pick 10 before the 2:00 mark to match the Bankroll Backtest.';
        } else if (waitingOnDraft) {
          headline = `Leave It — Waiting for Full Draft (${draftedCount}/10 Heroes)`;
          plainReason =
            'Enter or wait for all 10 drafted heroes to lock in. Polymarket EV and the bet call update automatically as soon as the 5v5 draft finishes.';
        } else if (missingOdds) {
          headline = 'Leave It — No Live Polymarket Map Line';
          plainReason =
            'No active Polymarket individual-map market is matched for these two teams right now.';
        } else if (isSeriesOnly) {
          headline = 'Leave It — Series Line Only (No Single-Map Market)';
          plainReason =
            'Only a BO3 series line is available. The Bankroll Backtest edge is validated on individual map winners, not full series.';
        } else if (shouldBet) {
          headline = `Bet on ${pickName} at ${(activeSide.marketPrice * 100).toFixed(1)}¢`;
          plainReason = `Post-draft model prices ${pickName} at ${(
            activeSide.modelProb * 100
          ).toFixed(1)}% vs ${(activeSide.marketPrice * 100).toFixed(1)}¢ Polymarket ask (+${activeSide.evPct.toFixed(
            1
          )}% EV · ${activePolyMeta.marketLabel}${
            activeLiveMatch && activeLiveMatch.game_time > 0 ? ` · ${liveClockStr} clock` : ''
          }).`;
        } else if (activeSide.evPct <= 0) {
          plainReason = `No positive edge on either side after draft (${activePolyMeta.marketLabel}). Skip this map.`;
        } else if (activeSide.blockedReason) {
          plainReason = `Blocked by safety rule: ${activeSide.blockedReason} (${activePolyMeta.marketLabel}).`;
        } else {
          plainReason = `Best edge is only +${activeSide.evPct.toFixed(
            1
          )}% EV — below the +${DEFAULT_RISK_SETTINGS.minEvPct}% minimum needed to bet.`;
        }

        const snapClockStr = gameStartSnap
          ? `${Math.floor(gameStartSnap.gameTimeSec / 60)}:${String(
              gameStartSnap.gameTimeSec % 60
            ).padStart(2, '0')}`
          : '';
        const snapStakeUsd = gameStartSnap
          ? (bankrollUsd * gameStartSnap.quarterKellyPct) / 100
          : 0;

        return (
          <section
            className={`rounded-lg p-5 border space-y-3 ${
              shouldBet
                ? 'bg-emerald-950/35 border-emerald-500/50'
                : 'bg-[#111827] border-slate-800'
            }`}
          >
            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
              <div className="space-y-1.5 min-w-0">
                <div className="flex flex-wrap items-center gap-2.5">
                  <span
                    className={`px-2.5 py-0.5 text-xs font-bold tracking-wide uppercase rounded ${
                      shouldBet
                        ? 'bg-emerald-500 text-slate-950'
                        : 'bg-slate-800 text-slate-300 border border-slate-700'
                    }`}
                  >
                    {shouldBet ? 'PLACE BET' : 'LEAVE IT'}
                  </span>
                  <span className="text-base sm:text-lg font-bold text-slate-50">{headline}</span>
                </div>
                <p className="text-xs text-slate-300">{plainReason}</p>
              </div>

              <div className="flex flex-wrap sm:flex-nowrap items-center gap-4 shrink-0 border-t lg:border-t-0 lg:border-l border-slate-800 pt-3 lg:pt-0 lg:pl-5">
                <div className="font-mono tabular-nums">
                  <div className="text-[11px] text-slate-400">
                    σ-Adjusted 1/4 Kelly
                    {shouldBet && activeSide.uncertaintyDiscount < 0.98
                      ? ` (×${activeSide.uncertaintyDiscount.toFixed(2)})`
                      : ''}
                  </div>
                  <div
                    className={`text-xl font-bold ${
                      shouldBet ? 'text-emerald-400' : 'text-slate-500'
                    }`}
                  >
                    {kellyPct.toFixed(2)}% of bankroll
                  </div>
                  <div className="text-[11px] text-slate-400">
                    {shouldBet
                      ? `$${stakeUsd.toFixed(2)} to win +$${potentialProfitUsd.toFixed(2)} · β=${(
                          bettingEval.appliedDraftBeta ?? DEFAULT_RISK_SETTINGS.draftResidualBeta
                        ).toFixed(2)}`
                      : `Power-devig ${(activeSide.deviggedProb * 100).toFixed(1)}% · $0.00 stake`}
                  </div>
                </div>

                <label className="block w-28">
                  <span className="text-[11px] text-slate-400 block">My Bankroll ($)</span>
                  <input
                    type="number"
                    min={1}
                    max={1000000}
                    step={10}
                    value={bankrollUsd}
                    onChange={(e) => {
                      const v = Math.max(1, Number(e.target.value) || 0);
                      setBankrollUsd(v);
                      try {
                        window.localStorage.setItem('aegis_bankroll_usd', String(v));
                      } catch {
                        // ignore storage errors
                      }
                    }}
                    className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-[#0B0F17] border border-slate-700 rounded text-slate-100 focus:outline-none focus:border-amber-500"
                  />
                </label>
              </div>
            </div>

            {isAlreadyInGame && (
              <div className="pt-3 border-t border-slate-800/90 text-xs text-slate-300">
                {gameStartSnap ? (
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                    <span className="text-slate-400 font-medium">
                      Game-Start Call ({snapClockStr} · {gameStartSnap.marketLabel}):
                    </span>
                    <span
                      className={`font-semibold ${
                        gameStartSnap.action === 'PLACE BET'
                          ? 'text-emerald-400'
                          : 'text-slate-200'
                      }`}
                    >
                      {gameStartSnap.action === 'PLACE BET'
                        ? `PLACE BET on ${gameStartSnap.sideName}`
                        : `LEAVE IT (best side: ${gameStartSnap.sideName})`}
                    </span>
                    <span className="font-mono tabular-nums text-slate-300">
                      Ask {gameStartSnap.askPriceCents.toFixed(1)}¢ · Model{' '}
                      {gameStartSnap.modelProbPct.toFixed(1)}% · EV{' '}
                      {gameStartSnap.evPct >= 0 ? '+' : ''}
                      {gameStartSnap.evPct.toFixed(1)}%
                    </span>
                    {gameStartSnap.action === 'PLACE BET' ? (
                      <span className="font-mono tabular-nums text-emerald-400">
                        1/4 Kelly {gameStartSnap.quarterKellyPct.toFixed(2)}% ($
                        {snapStakeUsd.toFixed(2)})
                      </span>
                    ) : (
                      <span className="text-slate-400">{gameStartSnap.reason}</span>
                    )}
                  </div>
                ) : (
                  <div className="text-slate-400">
                    <span className="font-medium text-slate-300">Game-Start Call:</span> App not
                    active when game started
                  </div>
                )}
              </div>
            )}
          </section>
        );
      })()}

      {/* Two-Column Radiant vs Dire Draft & Roster Builder */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6 items-stretch">
        {renderTeamDraftColumn(
          'radiant',
          radiantTeamId,
          radiantTeam,
          radiantProfile,
          radiantSlots,
          setRadiantSlots
        )}
        {renderTeamDraftColumn(
          'dire',
          direTeamId,
          direTeam,
          direProfile,
          direSlots,
          setDireSlots
        )}
      </div>

      {/* Neural Network Attribution + Draft Synergy & Counter Analysis */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Factor Group Attribution */}
        <section className="lg:col-span-5 bg-[#111827] border border-slate-800 rounded-lg p-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Stacked Ensemble Probability Drivers
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            Leave-group-out ablation shift (percentage points) across all 3 stacked model families
          </p>

          <div className="mt-5 space-y-4">
            {(prediction?.attributions ?? []).map((attr) => {
              const favorsRadiant = attr.deltaPct >= 0;
              const barWidth = Math.min(100, Math.abs(attr.deltaPct) * 5);
              return (
                <div key={attr.group} className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-medium text-slate-200">{attr.group}</span>
                    <span
                      className={`font-mono tabular-nums font-semibold ${
                        Math.abs(attr.deltaPct) < 0.25
                          ? 'text-slate-400'
                          : favorsRadiant
                          ? 'text-emerald-400'
                          : 'text-red-400'
                      }`}
                    >
                      {favorsRadiant ? '+' : ''}
                      {attr.deltaPct.toFixed(1)} pp {favorsRadiant ? '(Radiant)' : '(Dire)'}
                    </span>
                  </div>
                  <div className="h-2 bg-[#0B0F17] rounded overflow-hidden flex items-center">
                    <div className="w-1/2 flex justify-end pr-0.5">
                      {!favorsRadiant && (
                        <div
                          className="h-2 bg-red-500/85 rounded-l"
                          style={{ width: `${barWidth}%` }}
                        />
                      )}
                    </div>
                    <div className="w-px h-2 bg-slate-600 shrink-0" />
                    <div className="w-1/2 pl-0.5">
                      {favorsRadiant && (
                        <div
                          className="h-2 bg-emerald-500/85 rounded-r"
                          style={{ width: `${barWidth}%` }}
                        />
                      )}
                    </div>
                  </div>
                  <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                    {attr.detail}
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Pairwise Hero Synergy & Counter Breakdown */}
        <section className="lg:col-span-7 bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Draft Synergy & Counter Matchup Breakdown
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Top ally synergy pairs inside each draft and decisive Radiant-vs-Dire hero counters
              </p>
            </div>
            <div className="text-xs font-mono tabular-nums text-slate-400">
              Net Synergy:{' '}
              <strong
                className={
                  (prediction?.features.synergyDiff ?? 0) >= 0 ? 'text-emerald-400' : 'text-red-400'
                }
              >
                {((prediction?.features.synergyDiff ?? 0) * 100 >= 0 ? '+' : '')}
                {((prediction?.features.synergyDiff ?? 0) * 100).toFixed(2)}%
              </strong>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 md:divide-x divide-slate-800">
            {/* Ally Synergies */}
            <div className="p-4 space-y-3">
              <div className="text-xs font-semibold text-slate-300">Top Teammate Synergies</div>
              <div className="space-y-2">
                {[
                  ...(prediction?.radiantSynergyPairs.slice(0, 3).map((p) => ({ ...p, side: 'Radiant' as const })) ?? []),
                  ...(prediction?.direSynergyPairs.slice(0, 3).map((p) => ({ ...p, side: 'Dire' as const })) ?? []),
                ]
                  .filter((p) => p.games > 0)
                  .map((p, idx) => (
                    <div
                      key={`${p.side}-${p.heroA}-${p.heroB}-${idx}`}
                      className="flex items-center justify-between gap-2 py-1.5 border-b border-slate-800/60 last:border-0"
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <HeroAvatar hero={heroMap.get(p.heroA)} size="xs" />
                        <HeroAvatar hero={heroMap.get(p.heroB)} size="xs" />
                        <div className="min-w-0">
                          <div className="text-xs text-slate-200 truncate">
                            {heroMap.get(p.heroA)?.localized_name} + {heroMap.get(p.heroB)?.localized_name}
                          </div>
                          <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                            {p.side} · {p.games} pro games
                          </div>
                        </div>
                      </div>
                      <div
                        className={`text-xs font-mono tabular-nums font-semibold shrink-0 ${
                          p.synergyDelta >= 0 ? 'text-emerald-400' : 'text-red-400'
                        }`}
                      >
                        {p.synergyDelta >= 0 ? '+' : ''}
                        {(p.synergyDelta * 100).toFixed(1)}%
                      </div>
                    </div>
                  ))}
                {(!prediction ||
                  (prediction.radiantSynergyPairs.every((p) => p.games === 0) &&
                    prediction.direSynergyPairs.every((p) => p.games === 0))) && (
                  <div className="text-xs text-slate-500 py-4">
                    Draft heroes on both sides to inspect paired teammate synergies.
                  </div>
                )}
              </div>
            </div>

            {/* Enemy Counter Matchups */}
            <div className="p-4 space-y-3">
              <div className="text-xs font-semibold text-slate-300">Key Hero Counter Matchups</div>
              <div className="space-y-2">
                {(prediction?.topCounters ?? [])
                  .filter((c) => c.games > 0)
                  .slice(0, 6)
                  .map((c, idx) => (
                    <div
                      key={`${c.radiantHero}-${c.direHero}-${idx}`}
                      className="flex items-center justify-between gap-2 py-1.5 border-b border-slate-800/60 last:border-0"
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <HeroAvatar hero={heroMap.get(c.radiantHero)} size="xs" />
                        <span className="text-[10px] text-slate-500 font-mono">vs</span>
                        <HeroAvatar hero={heroMap.get(c.direHero)} size="xs" />
                        <div className="min-w-0">
                          <div className="text-xs text-slate-200 truncate">
                            {heroMap.get(c.radiantHero)?.localized_name} vs{' '}
                            {heroMap.get(c.direHero)?.localized_name}
                          </div>
                          <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                            {c.games} matchups · Rad {(c.radiantWinRate * 100).toFixed(1)}%
                          </div>
                        </div>
                      </div>
                      <div
                        className={`text-xs font-mono tabular-nums font-semibold shrink-0 ${
                          c.advantageDelta >= 0 ? 'text-emerald-400' : 'text-red-400'
                        }`}
                      >
                        {c.advantageDelta >= 0 ? '+' : ''}
                        {(c.advantageDelta * 100).toFixed(1)}%
                      </div>
                    </div>
                  ))}
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* Bottom Row: Head-to-Head Recent Season History & 10-Player Individual Performance Table */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Recent Season Head-to-Head Ledger */}
        <section className="lg:col-span-5 bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Head-to-Head History (Last Season)
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Direct meetings between {radiantTeam?.name ?? 'Radiant'} and {direTeam?.name ?? 'Dire'}
              </p>
            </div>
          </div>

          <div className="max-h-80 overflow-y-auto divide-y divide-slate-800/70">
            {headToHead && headToHead.matches.length > 0 ? (
              headToHead.matches.slice(0, 12).map((hm) => (
                <div
                  key={hm.match_id}
                  className="px-5 py-2.5 flex items-center justify-between gap-3 text-xs"
                >
                  <div className="min-w-0">
                    <div className="text-slate-200 truncate">{hm.league_name}</div>
                    <div className="text-[11px] text-slate-500 font-mono tabular-nums mt-0.5">
                      {new Date(hm.start_time * 1000).toLocaleDateString(undefined, {
                        month: 'short',
                        day: 'numeric',
                        year: 'numeric',
                      })}{' '}
                      · {Math.round(hm.duration / 60)}m · #{hm.match_id}
                    </div>
                  </div>
                  <div className="text-right shrink-0">
                    <div
                      className={`font-medium ${
                        hm.teamA_won ? 'text-emerald-400' : 'text-red-400'
                      }`}
                    >
                      {hm.teamA_won
                        ? radiantTeam?.tag || radiantTeam?.name || 'Radiant'
                        : direTeam?.tag || direTeam?.name || 'Dire'}{' '}
                      Won
                    </div>
                    <div className="text-[11px] text-slate-500">
                      {hm.teamA_was_radiant ? 'Played Radiant' : 'Played Dire'}
                    </div>
                  </div>
                </div>
              ))
            ) : (
              <div className="p-6 text-xs text-slate-400">
                {syncingTeam
                  ? 'Querying OpenDota team match history...'
                  : 'No direct head-to-head series found between these two rosters on OpenDota. The neural network automatically falls back to Bayesian neutral prior (50%) and weights Elo, draft synergy, and player history higher.'}
              </div>
            )}
          </div>
        </section>

        {/* Individual Player & Hero Performance Matrix */}
        <section className="lg:col-span-7 bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Individual Player & Hero Performance History
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Live OpenDota hero mastery blended with season KDA & GPM/XPM pace
              </p>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] font-medium text-slate-400 bg-[#0E1420]">
                  <th className="py-2.5 px-4">Side & Player</th>
                  <th className="py-2.5 px-4">Hero</th>
                  <th className="py-2.5 px-4 text-right">Hero WR</th>
                  <th className="py-2.5 px-4 text-right">Hero α</th>
                  <th className="py-2.5 px-4 text-right">Season WR</th>
                  <th className="py-2.5 px-4 text-right">GPM / XPM</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 text-xs">
                {(prediction?.playerEvaluations ?? []).map((pe) => {
                  const hero = pe.heroId ? heroMap.get(pe.heroId) : undefined;
                  return (
                    <tr
                      key={`${pe.side}-${pe.slotIndex}`}
                      className="hover:bg-slate-800/30 transition-colors"
                    >
                      <td className="py-2 px-4">
                        <span
                          className={`font-medium mr-2 ${
                            pe.side === 'radiant' ? 'text-emerald-400' : 'text-red-400'
                          }`}
                        >
                          {pe.side === 'radiant' ? 'R' : 'D'}
                          {pe.slotIndex + 1}
                        </span>
                        <span className="text-slate-200">{pe.playerName}</span>
                      </td>
                      <td className="py-2 px-4">
                        <div className="flex items-center gap-2">
                          <HeroAvatar hero={hero} size="xs" />
                          <span className="text-slate-300 truncate max-w-[120px]">
                            {hero?.localized_name ?? '—'}
                          </span>
                        </div>
                      </td>
                      <td className="py-2 px-4 text-right font-mono tabular-nums">
                        <span
                          className={
                            pe.heroWinRate >= 0.54
                              ? 'text-emerald-400'
                              : pe.heroWinRate <= 0.46
                              ? 'text-red-400'
                              : 'text-slate-200'
                          }
                        >
                          {(pe.heroWinRate * 100).toFixed(1)}%
                        </span>
                        <span className="text-slate-500 ml-1">({pe.heroGames})</span>
                      </td>
                      <td className="py-2 px-4 text-right font-mono tabular-nums">
                        <span
                          className={
                            pe.heroAlpha >= 0.025
                              ? 'text-emerald-400 font-semibold'
                              : pe.heroAlpha <= -0.025
                              ? 'text-red-400 font-semibold'
                              : 'text-slate-400'
                          }
                        >
                          {pe.heroAlpha >= 0 ? '+' : ''}
                          {(pe.heroAlpha * 100).toFixed(1)}%
                        </span>
                      </td>
                      <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-300">
                        {(pe.overallWinRate * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 px-4 text-right font-mono tabular-nums text-slate-400">
                        {Math.round(pe.avgGpm)} / {Math.round(pe.avgXpm)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Hero Selection Modal */}
      <HeroPickerModal
        isOpen={pickerTarget !== null}
        sideLabel={pickerTarget?.side === 'radiant' ? 'Radiant' : 'Dire'}
        slotLabel={pickerTarget ? ROLE_LABELS[pickerTarget.slotIdx] : ''}
        heroes={heroes}
        takenHeroIds={takenHeroIds}
        currentHeroId={
          pickerTarget
            ? (pickerTarget.side === 'radiant' ? radiantSlots : direSlots)[pickerTarget.slotIdx]
                ?.heroId ?? null
            : null
        }
        onSelect={(heroId) => {
          if (!pickerTarget) return;
          setLoadedMatchMeta(null);
          const updater = (prev: PlayerSlotAssignment[]) =>
            prev.map((s, i) => (i === pickerTarget.slotIdx ? { ...s, heroId } : s));
          if (pickerTarget.side === 'radiant') setRadiantSlots(updater);
          else setDireSlots(updater);
        }}
        onClear={() => {
          if (!pickerTarget) return;
          setLoadedMatchMeta(null);
          const updater = (prev: PlayerSlotAssignment[]) =>
            prev.map((s, i) => (i === pickerTarget.slotIdx ? { ...s, heroId: null } : s));
          if (pickerTarget.side === 'radiant') setRadiantSlots(updater);
          else setDireSlots(updater);
        }}
        onClose={() => setPickerTarget(null)}
      />
    </div>
  );
}
