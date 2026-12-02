import type {
  CounterPairDetail,
  FeatureDefinition,
  FeatureKey,
  HeadToHeadResponse,
  HeroMatchupEntry,
  HeroStat,
  MapSideStats,
  PatchSideSummary,
  PickBan,
  PlayerPerformanceResponse,
  PlayerSlotAssignment,
  PlayerSlotEvaluation,
  ProMatchRecord,
  ProTeam,
  SynergyPairDetail,
  TeamProfileResponse,
  TeamSideSplit,
  TrainingSample,
} from '../types/dota';

export const FEATURE_DEFINITIONS: FeatureDefinition[] = [
  {
    key: 'teamEloDiff',
    label: 'Side-Adj Team Glicko',
    group: 'Team & H2H',
    description: 'Leak-free chronological team Glicko rating differential (Radiant minus Dire) with Radiant side-offset adjustment and adaptive RD step sizing.',
  },
  {
    key: 'playerEloDiff',
    label: '5-Player Roster Glicko',
    group: 'Team & H2H',
    description: 'Chronological individual Glicko rating averaged across the 5 actual lobby players (captures stand-ins and roster swaps with zero future leakage).',
  },
  {
    key: 'oppAdjFormDiff',
    label: 'Opponent-Adjusted Form',
    group: 'Team & H2H',
    description: '30-day Elo-surprise form (actual result minus side-adjusted expected win probability) preventing Tier-2 win-streak inflation.',
  },
  {
    key: 'tournamentMomentumDiff',
    label: '7-Day LAN Momentum',
    group: 'Team & H2H',
    description: 'Short-horizon 7-day opponent-adjusted momentum capturing current tournament form.',
  },
  {
    key: 'teamSideAffinityDiff',
    label: 'Team Map-Side Split Alpha',
    group: 'Team & H2H',
    description: 'De-confounded Radiant vs Dire excess win rate for each team on their assigned side (net of overall team strength and global map side bias).',
  },
  {
    key: 'h2hWinRateDiff',
    label: 'Head-to-Head Win Rate',
    group: 'Team & H2H',
    description: 'Bayesian-smoothed chronological Head-to-Head win rate between Radiant and Dire.',
  },
  {
    key: 'h2hMomentum',
    label: 'Head-to-Head Recency',
    group: 'Team & H2H',
    description: 'Exponentially decayed momentum across recent direct meetings between the two rosters.',
  },
  {
    key: 'inSeriesMomentum',
    label: 'In-Series Momentum',
    group: 'Team & H2H',
    description: 'Net map lead established between these two teams within the same active series (4-hour window).',
  },
  {
    key: 'patchHeroWinDiff',
    label: 'Current-Patch Hero WR',
    group: 'Hero Meta & Synergy',
    description: 'Patch-weighted (4× current patch vs prior patch) and 22-day time-decayed hero win rate differential.',
  },
  {
    key: 'synergyDiff',
    label: 'Patch-Decayed Hero Synergy',
    group: 'Hero Meta & Synergy',
    description: 'Patch-weighted & 45-day time-decayed ally pair synergy across all 10 teammate hero combinations (Radiant minus Dire).',
  },
  {
    key: 'counterMatchupDiff',
    label: 'Patch-Decayed 25-Pair Counters',
    group: 'Hero Meta & Synergy',
    description: 'Patch-weighted & 45-day time-decayed mean counter advantage across all 25 Radiant-vs-Dire hero pairings.',
  },
  {
    key: 'hardCounterTailDiff',
    label: 'Hard-Counter Tail Spike',
    group: 'Hero Meta & Synergy',
    description: 'Asymmetry between Radiant’s strongest hard counter and Dire’s strongest hard counter (captures cheese/unplayable matchups).',
  },
  {
    key: 'lastPickLeverageDiff',
    label: 'Last-Pick Counter Leverage',
    group: 'Draft & Composition',
    description: 'Realized decayed counter advantage of Pick 10 against the opposing 5 heroes (signed Radiant minus Dire).',
  },
  {
    key: 'draftScalingDiff',
    label: 'Draft Scaling vs Tempo',
    group: 'Draft & Composition',
    description: 'Late-game carry/scaling vs early push/tempo structural composition differential derived from hero roles and attributes.',
  },
  {
    key: 'draftControlDiff',
    label: 'Teamfight & Disable Control',
    group: 'Draft & Composition',
    description: 'Hard disable, initiation, and teamfight lock-down differential across the 5v5 hero roles.',
  },
  {
    key: 'draftRangeBalanceDiff',
    label: 'Melee / Ranged Structure',
    group: 'Draft & Composition',
    description: 'Lane and teamfight geometry score penalizing overcrowded melee drafts and imbalanced attack-range compositions.',
  },
  {
    key: 'playerOverallWinDiff',
    label: 'Player Season Win Rate',
    group: 'Player History',
    description: 'Recency-smoothed chronological win rate across the 5 Radiant players versus 5 Dire players.',
  },
  {
    key: 'playerHeroAlphaDiff',
    label: 'Pure Player-Hero Alpha',
    group: 'Player History',
    description: 'De-confounded Bayesian excess win rate of each player on their drafted hero strictly above their own baseline win rate.',
  },
  {
    key: 'playerHeroExpDiff',
    label: 'Player-Hero Comfort',
    group: 'Player History',
    description: 'Log-scaled pro match volume played by each player on their assigned hero.',
  },
  {
    key: 'playerFarmPaceDiff',
    label: 'Duration-Adj Farm Residual',
    group: 'Player History',
    description: 'Match-duration normalized GPM+XPM residual above expected pro tempo (de-confounded from match length).',
  },
];

export const FEATURE_KEYS: FeatureKey[] = FEATURE_DEFINITIONS.map((f) => f.key);

/**
 * Pure combinatorial post-draft hero-interaction signals used by Draft-Residual Edge mode.
 * Isolates the 35-pair ally synergy, 25-pair enemy counters, worst hard-counter tail spike,
 * and Pick-10 counter leverage revealed during drafting — excluding public pre-draft/hype
 * factors (series score, meta WR, signature-hero narratives) already priced by Polymarket.
 */
export const DRAFT_EDGE_FEATURE_KEYS: FeatureKey[] = [
  'synergyDiff',
  'counterMatchupDiff',
  'hardCounterTailDiff',
  'lastPickLeverageDiff',
];

const PAIR_DECAY_DAYS = 45;
const HERO_PATCH_STEP_DECAY = 0.35; // Current-patch hero games carry ~2.9× weight vs previous patch
const PAIR_PATCH_STEP_DECAY = 0.72; // Current-patch pair interactions carry ~1.4× weight while preserving sparse counter coverage on new patches
const TEAM_PATCH_STEP_DECAY = 0.65; // Team form & side splits carry ~1.5× weight on current patch
const INITIAL_ELO = 1200;
const INITIAL_RD = 220;
const MIN_RD = 45;
const MAX_RD = 260;

interface DecayedWinLossStat {
  effGames: number;
  effWins: number;
  rawGames: number;
  lastTime: number;
  lastPatch?: number;
}

interface WinLossStat {
  games: number;
  wins: number;
}

interface TeamResult {
  won: boolean;
  surprise: number; // actual - side-adjusted expected Glicko probability
  time: number;
  isRadiant: boolean;
  patch?: number;
}

interface TeamState {
  elo: number;
  rd: number;
  lastMatchTime: number;
  recentResults: TeamResult[];
}

interface H2HRecord {
  time: number;
  lowerIdWon: boolean;
}

interface HeroPatchEvent {
  time: number;
  won: boolean;
  patch?: number;
}

interface PlayerAccumulator {
  elo: number;
  rd: number;
  lastMatchTime: number;
  games: number;
  wins: number;
  totalKda: number;
  totalGpm: number;
  totalXpm: number;
  totalFarmResidual: number;
  heroStats: Map<number, WinLossStat>;
}

export interface SeasonKnowledgeBase {
  heroMap: Map<number, HeroStat>;
  teamMap: Map<number, ProTeam>;
  heroWinRates: Map<number, number>;
  heroPatchPower: Map<number, number>;
  heroPatchEffectiveGames: Map<number, number>;
  heroContestRates: Map<number, number>;
  teamStates: Map<number, TeamState>;
  h2hHistory: Map<string, H2HRecord[]>;
  allyPairs: Map<string, DecayedWinLossStat>;
  enemyPairs: Map<string, DecayedWinLossStat>;
  playerStats: Map<number, PlayerAccumulator>;
  mapSideStats: MapSideStats;
  latestPatchId?: number;
  latestPatchName: string;
  totalMatchesProcessed: number;
  latestMatchTime: number;
}

function pairKey(a: number, b: number): string {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

function directedPairKey(heroA: number, heroB: number): string {
  return `${heroA}>${heroB}`;
}

function teamPairKey(a: number, b: number): string {
  return a < b ? `${a}_${b}` : `${b}_${a}`;
}

function smoothRate(wins: number, games: number, priorRate = 0.5, priorWeight = 8): number {
  return (wins + priorRate * priorWeight) / (games + priorWeight);
}

function inflateRd(rd: number, lastMatchTime: number, currentTime: number): number {
  if (lastMatchTime <= 0 || currentTime <= lastMatchTime) return rd;
  const daysInactive = Math.max(0, (currentTime - lastMatchTime) / 86400);
  return Math.min(MAX_RD, Math.sqrt(rd * rd + 2.4 * daysInactive));
}

function patchStepFactor(
  eventPatch: number | undefined,
  refPatch: number | undefined,
  stepDecay: number
): number {
  if (eventPatch === undefined || refPatch === undefined || refPatch <= eventPatch) return 1.0;
  return Math.pow(stepDecay, Math.min(3, refPatch - eventPatch));
}

function radiantWinRateToEloOffset(radWr: number): number {
  const clamped = Math.max(0.42, Math.min(0.58, radWr));
  return Math.max(-35, Math.min(35, 400 * Math.log10(clamped / (1 - clamped))));
}

function decayPairStat(
  st: DecayedWinLossStat | undefined,
  refTime: number,
  refPatch?: number
): { effGames: number; effWins: number; rawGames: number } {
  if (!st || st.effGames <= 0) return { effGames: 0, effWins: 0, rawGames: 0 };
  const ageDays = Math.max(0, (refTime - st.lastTime) / 86400);
  const timeFactor = Math.exp(-ageDays / PAIR_DECAY_DAYS);
  const pFactor = patchStepFactor(st.lastPatch, refPatch, PAIR_PATCH_STEP_DECAY);
  const factor = timeFactor * pFactor;
  return {
    effGames: st.effGames * factor,
    effWins: st.effWins * factor,
    rawGames: st.rawGames,
  };
}

function updateDecayedPairMap(
  map: Map<string, DecayedWinLossStat>,
  key: string,
  won: boolean,
  matchTime: number,
  matchPatch?: number
): void {
  const prev = map.get(key);
  if (!prev) {
    map.set(key, {
      effGames: 1,
      effWins: won ? 1 : 0,
      rawGames: 1,
      lastTime: matchTime,
      lastPatch: matchPatch,
    });
    return;
  }
  const ageDays = Math.max(0, (matchTime - prev.lastTime) / 86400);
  const timeFactor = Math.exp(-ageDays / PAIR_DECAY_DAYS);
  const pFactor = patchStepFactor(prev.lastPatch, matchPatch, PAIR_PATCH_STEP_DECAY);
  const factor = timeFactor * pFactor;
  prev.effGames = prev.effGames * factor + 1;
  prev.effWins = prev.effWins * factor + (won ? 1 : 0);
  prev.rawGames += 1;
  prev.lastTime = Math.max(prev.lastTime, matchTime);
  if (matchPatch !== undefined) {
    prev.lastPatch = prev.lastPatch !== undefined ? Math.max(prev.lastPatch, matchPatch) : matchPatch;
  }
}

function computeOppAdjForm(
  results: TeamResult[],
  refTime: number,
  decayDays: number,
  priorWeight = 3.5,
  refPatch?: number
): number {
  if (results.length === 0) return 0;
  let weightedSurprise = 0;
  let totalWeight = 0;
  const recent = results.slice(-30);
  for (let i = 0; i < recent.length; i++) {
    const r = recent[i];
    const ageDays = Math.max(0, (refTime - r.time) / 86400);
    if (ageDays > decayDays * 4.5) continue;
    const weight =
      Math.exp(-ageDays / decayDays) * patchStepFactor(r.patch, refPatch, TEAM_PATCH_STEP_DECAY);
    weightedSurprise += r.surprise * weight;
    totalWeight += weight;
  }
  return totalWeight > 0 ? weightedSurprise / (totalWeight + priorWeight) : 0;
}

function computeDecayedWinRate(
  results: TeamResult[],
  refTime: number,
  decayDays: number,
  priorWeight = 3,
  refPatch?: number
): number {
  if (results.length === 0) return 0.5;
  let weightedWins = 0;
  let totalWeight = 0;
  const recent = results.slice(-35);
  for (let i = 0; i < recent.length; i++) {
    const r = recent[i];
    const ageDays = Math.max(0, (refTime - r.time) / 86400);
    const weight =
      Math.exp(-ageDays / decayDays) * patchStepFactor(r.patch, refPatch, TEAM_PATCH_STEP_DECAY);
    weightedWins += (r.won ? 1 : 0) * weight;
    totalWeight += weight;
  }
  return (weightedWins + 0.5 * priorWeight) / (totalWeight + priorWeight);
}

function computeTeamSideSplit(
  results: TeamResult[],
  refTime: number,
  refPatch: number | undefined,
  globalRadWr: number
): TeamSideSplit {
  if (results.length === 0) {
    return {
      radiantGames: 0,
      radiantWins: 0,
      radiantWinRate: 0.5,
      direGames: 0,
      direWins: 0,
      direWinRate: 0.5,
      radiantSideAlpha: 0,
      direSideAlpha: 0,
    };
  }

  let radiantGames = 0;
  let radiantWins = 0;
  let direGames = 0;
  let direWins = 0;
  let wAllWins = 0;
  let wAllTot = 0;
  let wRadWins = 0;
  let wRadTot = 0;
  let wDireWins = 0;
  let wDireTot = 0;

  const recent = results.slice(-60);
  for (let i = 0; i < recent.length; i++) {
    const r = recent[i];
    const ageDays = Math.max(0, (refTime - r.time) / 86400);
    const w = Math.exp(-ageDays / 60) * patchStepFactor(r.patch, refPatch, TEAM_PATCH_STEP_DECAY);
    wAllWins += (r.won ? 1 : 0) * w;
    wAllTot += w;
    if (r.isRadiant) {
      radiantGames++;
      if (r.won) radiantWins++;
      wRadWins += (r.won ? 1 : 0) * w;
      wRadTot += w;
    } else {
      direGames++;
      if (r.won) direWins++;
      wDireWins += (r.won ? 1 : 0) * w;
      wDireTot += w;
    }
  }

  const overallDecayed = smoothRate(wAllWins, wAllTot, 0.5, 4);
  const mapBias = globalRadWr - 0.5;
  const radPrior = Math.max(0.15, Math.min(0.85, overallDecayed + mapBias));
  const direPrior = Math.max(0.15, Math.min(0.85, overallDecayed - mapBias));

  const radSmoothed = smoothRate(wRadWins, wRadTot, radPrior, 6);
  const direSmoothed = smoothRate(wDireWins, wDireTot, direPrior, 6);

  return {
    radiantGames,
    radiantWins,
    radiantWinRate: radiantGames > 0 ? radiantWins / radiantGames : radPrior,
    direGames,
    direWins,
    direWinRate: direGames > 0 ? direWins / direGames : direPrior,
    radiantSideAlpha: radSmoothed - radPrior,
    direSideAlpha: direSmoothed - direPrior,
  };
}

function computePatchHeroStats(
  events: HeroPatchEvent[] | undefined,
  refTime: number,
  refPatch?: number,
  priorWr = 0.5,
  priorWeight = 14
): { wr: number; effGames: number; power: number } {
  if (!events || events.length === 0) {
    return { wr: priorWr, effGames: 0, power: (priorWr - 0.5) * 0.5 };
  }
  let wWins = 0;
  let wTotal = 0;
  for (let i = events.length - 1; i >= 0; i--) {
    const ev = events[i];
    const ageDays = Math.max(0, (refTime - ev.time) / 86400);
    if (ageDays > 75) break;
    const timeDecay = Math.exp(-ageDays / 22);
    const pFactor = patchStepFactor(ev.patch, refPatch, HERO_PATCH_STEP_DECAY);
    const weight = timeDecay * pFactor;
    wWins += (ev.won ? 1 : 0) * weight;
    wTotal += weight;
  }
  const wr = smoothRate(wWins, wTotal, priorWr, priorWeight);
  const power = (wr - 0.5) * Math.log1p(wTotal);
  return { wr, effGames: wTotal, power };
}

function computeDraftCompositionMetrics(
  heroIds: number[],
  heroMap: Map<number, HeroStat>
): { scaling: number; control: number; rangeBalance: number } {
  if (heroIds.length === 0) {
    return { scaling: 0, control: 0, rangeBalance: 0 };
  }
  let scalingSum = 0;
  let controlSum = 0;
  let meleeCount = 0;
  let validCount = 0;

  for (const id of heroIds) {
    const h = heroMap.get(id);
    if (!h) continue;
    validCount++;
    const roles = new Set(h.roles.map((r) => r.toLowerCase()));

    let heroScale = 0;
    if (roles.has('carry')) heroScale += 1.0;
    if (roles.has('escape')) heroScale += 0.35;
    if (roles.has('durable')) heroScale += 0.2;
    if (roles.has('pusher')) heroScale -= 0.65;
    if (roles.has('nuker')) heroScale -= 0.2;
    if (roles.has('support')) heroScale -= 0.25;
    if (h.primary_attr === 'agi') heroScale += 0.25;
    scalingSum += heroScale;

    let heroControl = 0;
    if (roles.has('disabler')) heroControl += 1.0;
    if (roles.has('initiator')) heroControl += 0.85;
    if (roles.has('nuker')) heroControl += 0.2;
    controlSum += heroControl;

    if (h.attack_type === 'Melee') meleeCount++;
  }

  if (validCount === 0) {
    return { scaling: 0, control: 0, rangeBalance: 0 };
  }

  // Optimal pro draft structure typically has ~2.2 melee heroes (e.g. 2 melee + 3 ranged or 3 melee + 2 ranged)
  const scaledMelee = (meleeCount / validCount) * 5;
  const rangeBalance = -Math.abs(scaledMelee - 2.2) * 0.35;

  return {
    scaling: scalingSum / validCount,
    control: controlSum / validCount,
    rangeBalance,
  };
}

export function extractLastPickInfo(
  picksBans: PickBan[] | undefined
): { side: 'radiant' | 'dire' | 'unknown'; heroId: number | null } {
  if (!picksBans || picksBans.length === 0) {
    return { side: 'unknown', heroId: null };
  }
  const picks = picksBans.filter((pb) => pb.is_pick && pb.hero_id > 0).sort((a, b) => a.order - b.order);
  if (picks.length === 0) {
    return { side: 'unknown', heroId: null };
  }
  const last = picks[picks.length - 1];
  return {
    side: last.team === 0 ? 'radiant' : 'dire',
    heroId: last.hero_id,
  };
}

function expectedGpmXpmForDuration(durationSec: number): number {
  const durationMin = Math.max(15, Math.min(75, durationSec / 60 || 35));
  return 760 + 5.8 * durationMin;
}

/**
 * Builds strictly leak-free chronological walk-forward training samples AND
 * the up-to-date SeasonKnowledgeBase from OpenDota professional matches.
 *
 * CRITICAL QUANT INVARIANT:
 * Historical team & player ratings NEVER read current-day OpenDota `/teams` ratings
 * (which would leak future tournament outcomes backwards). All ratings initialize at
 * a neutral prior (1200, RD=220) and evolve strictly chronologically with Radiant
 * side-advantage adjustment.
 */
export function buildTrainingDatasetAndKnowledgeBase(
  matches: ProMatchRecord[],
  heroes: HeroStat[],
  teams: ProTeam[]
): { samples: TrainingSample[]; kb: SeasonKnowledgeBase } {
  const heroMap = new Map<number, HeroStat>();
  const teamMap = new Map<number, ProTeam>();
  const heroContestRates = new Map<number, number>();

  let maxContest = 1;
  for (const h of heroes) {
    heroMap.set(h.id, h);
    const contest = h.pro_pick + h.pro_ban;
    if (contest > maxContest) maxContest = contest;
  }
  for (const h of heroes) {
    heroContestRates.set(h.id, (h.pro_pick + h.pro_ban) / maxContest);
  }
  for (const t of teams) {
    teamMap.set(t.team_id, t);
  }

  const chronological = [...matches].sort((a, b) => a.start_time - b.start_time);

  const teamStates = new Map<number, TeamState>();
  const h2hHistory = new Map<string, H2HRecord[]>();
  const allyPairs = new Map<string, DecayedWinLossStat>();
  const enemyPairs = new Map<string, DecayedWinLossStat>();
  const playerStats = new Map<number, PlayerAccumulator>();
  const heroPatchEvents = new Map<number, HeroPatchEvent[]>();

  const getTeamState = (teamId: number): TeamState => {
    let st = teamStates.get(teamId);
    if (!st) {
      // Strictly neutral leak-free initialization (no future /teams rating seeding!)
      st = { elo: INITIAL_ELO, rd: INITIAL_RD, lastMatchTime: 0, recentResults: [] };
      teamStates.set(teamId, st);
    }
    return st;
  };

  const getPlayerAcc = (accountId: number): PlayerAccumulator => {
    let acc = playerStats.get(accountId);
    if (!acc) {
      acc = {
        elo: INITIAL_ELO,
        rd: INITIAL_RD,
        lastMatchTime: 0,
        games: 0,
        wins: 0,
        totalKda: 0,
        totalGpm: 0,
        totalXpm: 0,
        totalFarmResidual: 0,
        heroStats: new Map(),
      };
      playerStats.set(accountId, acc);
    }
    return acc;
  };

  const patchSideAccum = new Map<number, { games: number; radWins: number; name: string }>();
  let overallGames = 0;
  let overallRadWins = 0;
  let latestPatchId: number | undefined;
  let latestPatchName = 'Current';

  const getWalkForwardHero = (heroId: number, refTime: number, refPatch?: number) =>
    computePatchHeroStats(heroPatchEvents.get(heroId), refTime, refPatch, 0.5, 14);

  const computeTeamSynergyOnline = (
    heroIds: number[],
    refTime: number,
    refPatch?: number
  ): number => {
    let sum = 0;
    let count = 0;
    for (let i = 0; i < heroIds.length; i++) {
      for (let j = i + 1; j < heroIds.length; j++) {
        const a = heroIds[i];
        const b = heroIds[j];
        const st = decayPairStat(allyPairs.get(pairKey(a, b)), refTime, refPatch);
        const expected =
          (getWalkForwardHero(a, refTime, refPatch).wr +
            getWalkForwardHero(b, refTime, refPatch).wr) /
          2;
        if (st.effGames >= 1.0) {
          const wr = smoothRate(st.effWins, st.effGames, expected, 6);
          sum += wr - expected;
        }
        count++;
      }
    }
    return count > 0 ? sum / count : 0;
  };

  const computeCounterMatrixOnline = (
    radHeroes: number[],
    direHeroes: number[],
    refTime: number,
    refPatch?: number
  ): { mean: number; tailDiff: number; heroCounterEdge: (heroId: number, isRad: boolean) => number } => {
    let sum = 0;
    let count = 0;
    let maxRadEdge = 0;
    let maxDireEdge = 0;
    const perHeroSum = new Map<number, number>();
    const perHeroCnt = new Map<number, number>();

    for (const r of radHeroes) {
      const rBase = getWalkForwardHero(r, refTime, refPatch).wr;
      for (const d of direHeroes) {
        const dBase = getWalkForwardHero(d, refTime, refPatch).wr;
        const expected = 0.5 + (rBase - dBase) * 0.5;
        const st = decayPairStat(enemyPairs.get(directedPairKey(r, d)), refTime, refPatch);
        let delta = 0;
        if (st.effGames >= 1.0) {
          const wr = smoothRate(st.effWins, st.effGames, expected, 6);
          delta = wr - expected;
          if (delta > maxRadEdge) maxRadEdge = delta;
          if (-delta > maxDireEdge) maxDireEdge = -delta;
        }
        sum += delta;
        count++;
        perHeroSum.set(r, (perHeroSum.get(r) ?? 0) + delta);
        perHeroCnt.set(r, (perHeroCnt.get(r) ?? 0) + 1);
        perHeroSum.set(d, (perHeroSum.get(d) ?? 0) - delta);
        perHeroCnt.set(d, (perHeroCnt.get(d) ?? 0) + 1);
      }
    }

    return {
      mean: count > 0 ? sum / count : 0,
      tailDiff: maxRadEdge - maxDireEdge,
      heroCounterEdge: (heroId: number, isRad: boolean) => {
        const c = perHeroCnt.get(heroId) ?? 0;
        if (c === 0) return 0;
        const avg = (perHeroSum.get(heroId) ?? 0) / c;
        return isRad ? avg : -avg;
      },
    };
  };

  const samples: TrainingSample[] = [];
  let latestMatchTime = 0;

  for (const m of chronological) {
    if (m.start_time > latestMatchTime) latestMatchTime = m.start_time;
    if (m.patch !== undefined && (latestPatchId === undefined || m.patch >= latestPatchId)) {
      latestPatchId = m.patch;
      if (m.patch_name) latestPatchName = m.patch_name;
    }

    // Strictly prior chronological patch-aware Radiant baseline (zero lookahead!)
    const priorOverallRadWr = smoothRate(overallRadWins, overallGames, 0.5, 40);
    const curPatchSide = m.patch !== undefined ? patchSideAccum.get(m.patch) : undefined;
    const priorPatchRadWr = curPatchSide
      ? smoothRate(curPatchSide.radWins, curPatchSide.games, priorOverallRadWr, 30)
      : priorOverallRadWr;
    const dynamicRadiantEloOffset = radiantWinRateToEloOffset(priorPatchRadWr);

    const rState = getTeamState(m.radiant_team_id);
    const dState = getTeamState(m.dire_team_id);

    // Inflate RD for days of inactivity strictly prior to this match
    const rRdNow = inflateRd(rState.rd, rState.lastMatchTime, m.start_time);
    const dRdNow = inflateRd(dState.rd, dState.lastMatchTime, m.start_time);
    const ratingUncertainty = Math.min(1, Math.max(0, ((rRdNow + dRdNow) / 2 - 55) / 165));

    // 1. Side-adjusted Team Glicko, Patch-Weighted Form & Per-Team Side-Split Alpha
    const teamEloDiff = (rState.elo - dState.elo) / 400;
    const oppAdjFormDiff =
      computeOppAdjForm(rState.recentResults, m.start_time, 30, 3.5, m.patch) -
      computeOppAdjForm(dState.recentResults, m.start_time, 30, 3.5, m.patch);
    const tournamentMomentumDiff =
      computeOppAdjForm(rState.recentResults, m.start_time, 7, 2.5, m.patch) -
      computeOppAdjForm(dState.recentResults, m.start_time, 7, 2.5, m.patch);

    const rSideSplit = computeTeamSideSplit(rState.recentResults, m.start_time, m.patch, priorPatchRadWr);
    const dSideSplit = computeTeamSideSplit(dState.recentResults, m.start_time, m.patch, priorPatchRadWr);
    const teamSideAffinityDiff = rSideSplit.radiantSideAlpha - dSideSplit.direSideAlpha;

    // 2. Head-to-Head + In-Series Momentum strictly prior to this match
    const tKey = teamPairKey(m.radiant_team_id, m.dire_team_id);
    const priorH2h = h2hHistory.get(tKey) ?? [];
    const rIsLower = m.radiant_team_id < m.dire_team_id;
    let h2hRWins = 0;
    let h2hWeighted = 0;
    let h2hTotalW = 0;
    let inSeriesNet = 0;
    for (const rec of priorH2h) {
      const rWon = rIsLower ? rec.lowerIdWon : !rec.lowerIdWon;
      if (rWon) h2hRWins++;
      const ageSec = Math.max(0, m.start_time - rec.time);
      const ageDays = ageSec / 86400;
      const w = Math.exp(-ageDays / 90);
      h2hWeighted += (rWon ? 1 : -1) * w;
      h2hTotalW += w;
      if (ageSec <= 4 * 3600) {
        inSeriesNet += rWon ? 1 : -1;
      }
    }
    const h2hWinRateDiff = smoothRate(h2hRWins, priorH2h.length, 0.5, 4) - 0.5;
    const h2hMomentum = h2hTotalW > 0 ? h2hWeighted / (h2hTotalW + 2.5) : 0;
    const inSeriesMomentum = Math.max(-2, Math.min(2, inSeriesNet)) * 0.5;

    // 3. Patch-Weighted & Time-Decayed Hero WR, Ally Synergy, 25-Pair Counters & Tail Spike
    const avgHeroWr = (heroIds: number[]) => {
      if (heroIds.length === 0) return 0.5;
      let sum = 0;
      for (const h of heroIds) sum += getWalkForwardHero(h, m.start_time, m.patch).wr;
      return sum / heroIds.length;
    };
    const patchHeroWinDiff = avgHeroWr(m.radiant_heroes) - avgHeroWr(m.dire_heroes);
    const synergyDiff =
      computeTeamSynergyOnline(m.radiant_heroes, m.start_time, m.patch) -
      computeTeamSynergyOnline(m.dire_heroes, m.start_time, m.patch);
    const counterStats = computeCounterMatrixOnline(
      m.radiant_heroes,
      m.dire_heroes,
      m.start_time,
      m.patch
    );

    // 4. Draft Order & Structural Composition Features
    const lastPick = extractLastPickInfo(m.picks_bans);
    let lastPickLeverageDiff = 0;
    if (lastPick.side !== 'unknown' && lastPick.heroId !== null) {
      // Pure realized Pick-10 counter edge (Radiant-signed, free of First-Pick side confounding)
      const lpEdge = counterStats.heroCounterEdge(lastPick.heroId, lastPick.side === 'radiant');
      lastPickLeverageDiff = lpEdge * 4.0;
    }

    const radComp = computeDraftCompositionMetrics(m.radiant_heroes, heroMap);
    const direComp = computeDraftCompositionMetrics(m.dire_heroes, heroMap);
    const draftScalingDiff = radComp.scaling - direComp.scaling;
    const draftControlDiff = radComp.control - direComp.control;
    const draftRangeBalanceDiff = radComp.rangeBalance - direComp.rangeBalance;

    // 5. Individual 5-Player Glicko + De-Confounded Player-Hero Alpha & Duration-Adj Farm Pace
    const evalSidePlayers = (isRadiant: boolean, fallbackElo: number) => {
      const sidePlayers = m.players.filter((p) => (isRadiant ? p.player_slot < 128 : p.player_slot >= 128));
      if (sidePlayers.length === 0) {
        return { avgElo: fallbackElo, overallWR: 0.5, heroAlpha: 0, heroExp: 0, farmResidual: 0 };
      }
      let sumElo = 0;
      let sumWR = 0;
      let sumHeroAlpha = 0;
      let sumHeroExp = 0;
      let sumFarmRes = 0;
      for (const p of sidePlayers) {
        const acc = p.account_id ? playerStats.get(p.account_id) : undefined;
        if (acc && acc.games > 0) {
          const overallWR = smoothRate(acc.wins, acc.games, 0.5, 7);
          const hStat = acc.heroStats.get(p.hero_id);
          // Pure excess win rate on this hero strictly above player's own baseline (zero double-counting!)
          const heroWR = hStat ? smoothRate(hStat.wins, hStat.games, overallWR, 5) : overallWR;
          const heroAlpha = heroWR - overallWR;
          sumElo += acc.elo;
          sumWR += overallWR;
          sumHeroAlpha += heroAlpha;
          sumHeroExp += Math.log1p(hStat?.games ?? 0);
          sumFarmRes += acc.totalFarmResidual / acc.games;
        } else {
          sumElo += fallbackElo;
          sumWR += 0.5;
          sumHeroAlpha += 0;
          sumHeroExp += 0;
          sumFarmRes += 0;
        }
      }
      const n = sidePlayers.length;
      return {
        avgElo: sumElo / n,
        overallWR: sumWR / n,
        heroAlpha: sumHeroAlpha / n,
        heroExp: sumHeroExp / n,
        farmResidual: sumFarmRes / n,
      };
    };

    const rPlayers = evalSidePlayers(true, rState.elo);
    const dPlayers = evalSidePlayers(false, dState.elo);
    const playerEloDiff = (rPlayers.avgElo - dPlayers.avgElo) / 400;

    const rawFeatureMap: Record<FeatureKey, number> = {
      teamEloDiff,
      playerEloDiff,
      oppAdjFormDiff,
      tournamentMomentumDiff,
      teamSideAffinityDiff,
      h2hWinRateDiff,
      h2hMomentum,
      inSeriesMomentum,
      patchHeroWinDiff,
      synergyDiff,
      counterMatchupDiff: counterStats.mean,
      hardCounterTailDiff: counterStats.tailDiff,
      lastPickLeverageDiff,
      draftScalingDiff,
      draftControlDiff,
      draftRangeBalanceDiff,
      playerOverallWinDiff: rPlayers.overallWR - dPlayers.overallWR,
      playerHeroAlphaDiff: rPlayers.heroAlpha - dPlayers.heroAlpha,
      playerHeroExpDiff: rPlayers.heroExp - dPlayers.heroExp,
      playerFarmPaceDiff: (rPlayers.farmResidual - dPlayers.farmResidual) / 220,
    };

    samples.push({
      match_id: m.match_id,
      start_time: m.start_time,
      radiant_name: m.radiant_name,
      dire_name: m.dire_name,
      league_name: m.league_name,
      league_tier: m.league_tier,
      patch: m.patch,
      patch_name: m.patch_name,
      radiant_win: m.radiant_win ? 1 : 0,
      features: FEATURE_KEYS.map((k) => rawFeatureMap[k]),
      rawFeatureMap,
      ratingUncertainty,
      lastPickSide: lastPick.side,
    });

    // --- UPDATE ONLINE ACCUMULATORS STRICTLY AFTER RECORDING FEATURES ---
    overallGames += 1;
    if (m.radiant_win) overallRadWins += 1;
    if (m.patch !== undefined) {
      const ps = patchSideAccum.get(m.patch) ?? {
        games: 0,
        radWins: 0,
        name: m.patch_name || `Patch ${m.patch}`,
      };
      ps.games += 1;
      if (m.radiant_win) ps.radWins += 1;
      if (m.patch_name) ps.name = m.patch_name;
      patchSideAccum.set(m.patch, ps);
    }

    const isPremium = m.league_tier === 'premium';
    const expectedR =
      1 / (1 + Math.pow(10, (dState.elo - rState.elo - dynamicRadiantEloOffset) / 400));
    const actualR = m.radiant_win ? 1 : 0;
    const baseK = isPremium ? 34 : 26;
    const kRad = baseK * (0.65 + 0.75 * (rRdNow / INITIAL_RD));
    const kDire = baseK * (0.65 + 0.75 * (dRdNow / INITIAL_RD));

    rState.elo += kRad * (actualR - expectedR);
    dState.elo += kDire * ((1 - actualR) - (1 - expectedR));
    rState.rd = Math.max(MIN_RD, rRdNow * 0.92);
    dState.rd = Math.max(MIN_RD, dRdNow * 0.92);
    rState.lastMatchTime = m.start_time;
    dState.lastMatchTime = m.start_time;

    rState.recentResults.push({
      won: m.radiant_win,
      surprise: actualR - expectedR,
      time: m.start_time,
      isRadiant: true,
      patch: m.patch,
    });
    dState.recentResults.push({
      won: !m.radiant_win,
      surprise: (1 - actualR) - (1 - expectedR),
      time: m.start_time,
      isRadiant: false,
      patch: m.patch,
    });

    const h2hArr = h2hHistory.get(tKey) ?? [];
    h2hArr.push({
      time: m.start_time,
      lowerIdWon: rIsLower ? m.radiant_win : !m.radiant_win,
    });
    h2hHistory.set(tKey, h2hArr);

    for (const h of m.radiant_heroes) {
      const evs = heroPatchEvents.get(h) ?? [];
      evs.push({ time: m.start_time, won: m.radiant_win, patch: m.patch });
      heroPatchEvents.set(h, evs);
    }
    for (const h of m.dire_heroes) {
      const evs = heroPatchEvents.get(h) ?? [];
      evs.push({ time: m.start_time, won: !m.radiant_win, patch: m.patch });
      heroPatchEvents.set(h, evs);
    }

    const updateAllies = (list: number[], won: boolean) => {
      for (let i = 0; i < list.length; i++) {
        for (let j = i + 1; j < list.length; j++) {
          updateDecayedPairMap(allyPairs, pairKey(list[i], list[j]), won, m.start_time, m.patch);
        }
      }
    };
    updateAllies(m.radiant_heroes, m.radiant_win);
    updateAllies(m.dire_heroes, !m.radiant_win);

    for (const r of m.radiant_heroes) {
      for (const d of m.dire_heroes) {
        updateDecayedPairMap(enemyPairs, directedPairKey(r, d), m.radiant_win, m.start_time, m.patch);
        updateDecayedPairMap(enemyPairs, directedPairKey(d, r), !m.radiant_win, m.start_time, m.patch);
      }
    }

    // Update individual player Glicko + hero mastery + duration-normalized farm residual
    const expectedPlayerR =
      1 / (1 + Math.pow(10, (dPlayers.avgElo - rPlayers.avgElo - dynamicRadiantEloOffset) / 400));
    const baseKPlayer = isPremium ? 24 : 18;
    const expectedTempo = expectedGpmXpmForDuration(m.duration);

    for (const p of m.players) {
      if (!p.account_id) continue;
      const isRad = p.player_slot < 128;
      const won = isRad ? m.radiant_win : !m.radiant_win;
      const acc = getPlayerAcc(p.account_id);
      const pRdNow = inflateRd(acc.rd, acc.lastMatchTime, m.start_time);
      const kP = baseKPlayer * (0.7 + 0.65 * (pRdNow / INITIAL_RD));

      acc.elo += kP * ((won ? 1 : 0) - (isRad ? expectedPlayerR : 1 - expectedPlayerR));
      acc.rd = Math.max(MIN_RD, pRdNow * 0.93);
      acc.lastMatchTime = m.start_time;
      acc.games++;
      if (won) acc.wins++;
      const kda = (p.kills + p.assists) / Math.max(1, p.deaths);
      acc.totalKda += Math.min(kda, 15);
      acc.totalGpm += p.gold_per_min;
      acc.totalXpm += p.xp_per_min;
      acc.totalFarmResidual += p.gold_per_min + p.xp_per_min - expectedTempo;

      const hs = acc.heroStats.get(p.hero_id) ?? { games: 0, wins: 0 };
      hs.games++;
      if (won) hs.wins++;
      acc.heroStats.set(p.hero_id, hs);
    }
  }

  const refNow = latestMatchTime || Math.floor(Date.now() / 1000);
  const heroWinRates = new Map<number, number>();
  const heroPatchPower = new Map<number, number>();
  const heroPatchEffectiveGames = new Map<number, number>();

  for (const h of heroes) {
    const st = computePatchHeroStats(heroPatchEvents.get(h.id), refNow, latestPatchId, 0.5, 14);
    heroWinRates.set(h.id, st.wr);
    heroPatchPower.set(h.id, st.power);
    heroPatchEffectiveGames.set(h.id, st.effGames);
  }

  // Final current-patch & overall Map Side Advantage summary
  const overallRadiantWinRate = overallGames > 0 ? overallRadWins / overallGames : 0.5;
  const overallSmoothed = smoothRate(overallRadWins, overallGames, 0.5, 40);
  const patchBreakdown: PatchSideSummary[] = Array.from(patchSideAccum.entries())
    .map(([patchId, st]) => ({
      patchId,
      patchName: st.name,
      games: st.games,
      radiantWins: st.radWins,
      radiantWinRate: st.games > 0 ? st.radWins / st.games : 0.5,
    }))
    .sort((a, b) => b.patchId - a.patchId);

  const curSide = latestPatchId !== undefined ? patchSideAccum.get(latestPatchId) : undefined;
  const currentPatchGames = curSide?.games ?? overallGames;
  const currentPatchRadiantWins = curSide?.radWins ?? overallRadWins;
  const currentPatchRadiantWinRate =
    currentPatchGames > 0 ? currentPatchRadiantWins / currentPatchGames : 0.5;
  const currentPatchSmoothedRadiantWinRate = curSide
    ? smoothRate(curSide.radWins, curSide.games, overallSmoothed, 30)
    : overallSmoothed;
  const favoredSide: MapSideStats['favoredSide'] =
    currentPatchSmoothedRadiantWinRate >= 0.508
      ? 'Radiant'
      : currentPatchSmoothedRadiantWinRate <= 0.492
      ? 'Dire'
      : 'Even';

  const mapSideStats: MapSideStats = {
    currentPatchId: latestPatchId ?? null,
    currentPatchName: curSide?.name ?? latestPatchName,
    currentPatchGames,
    currentPatchRadiantWins,
    currentPatchRadiantWinRate,
    currentPatchSmoothedRadiantWinRate,
    overallGames,
    overallRadiantWins: overallRadWins,
    overallRadiantWinRate,
    favoredSide,
    radiantEloOffset: radiantWinRateToEloOffset(currentPatchSmoothedRadiantWinRate),
    patchBreakdown,
  };

  return {
    samples,
    kb: {
      heroMap,
      teamMap,
      heroWinRates,
      heroPatchPower,
      heroPatchEffectiveGames,
      heroContestRates,
      teamStates,
      h2hHistory,
      allyPairs,
      enemyPairs,
      playerStats,
      mapSideStats,
      latestPatchId,
      latestPatchName: mapSideStats.currentPatchName,
      totalMatchesProcessed: chronological.length,
      latestMatchTime: refNow,
    },
  };
}

export interface LiveMatchInputs {
  radiantTeamId: number | null;
  direTeamId: number | null;
  radiantProfile: TeamProfileResponse | null;
  direProfile: TeamProfileResponse | null;
  headToHead: HeadToHeadResponse | null;
  radiantSlots: PlayerSlotAssignment[];
  direSlots: PlayerSlotAssignment[];
  livePlayerPerf: Record<number, PlayerPerformanceResponse>;
  liveHeroMatchups: Record<number, HeroMatchupEntry[]>;
  lastPickSide?: 'radiant' | 'dire' | 'unknown';
  lastPickHeroId?: number | null;
}

export function buildLiveMatchFeatures(
  inputs: LiveMatchInputs,
  kb: SeasonKnowledgeBase
): {
  featureVector: number[];
  featureMap: Record<FeatureKey, number>;
  ratingUncertainty: number;
  radiantSynergyPairs: SynergyPairDetail[];
  direSynergyPairs: SynergyPairDetail[];
  topCounters: CounterPairDetail[];
  playerEvaluations: PlayerSlotEvaluation[];
  teamSummary: {
    radiantElo: number;
    direElo: number;
    radiantRd: number;
    direRd: number;
    radiantSeasonWinRate: number;
    direSeasonWinRate: number;
    radiantSideSplit: TeamSideSplit;
    direSideSplit: TeamSideSplit;
    mapSideStats: MapSideStats;
    h2hMatches: number;
    h2hRadiantWins: number;
    h2hDireWins: number;
  };
} {
  const nowSec = Math.max(kb.latestMatchTime, Math.floor(Date.now() / 1000));
  const refPatch = kb.latestPatchId;
  const globalRadWr = kb.mapSideStats.currentPatchSmoothedRadiantWinRate;
  const liveRadEloOffset = kb.mapSideStats.radiantEloOffset;

  const getTeamRating = (teamId: number | null): { elo: number; rd: number } => {
    if (!teamId) return { elo: INITIAL_ELO, rd: INITIAL_RD };
    const st = kb.teamStates.get(teamId);
    if (st) {
      return {
        elo: st.elo,
        rd: inflateRd(st.rd, st.lastMatchTime, nowSec),
      };
    }
    return { elo: INITIAL_ELO, rd: INITIAL_RD };
  };

  const getTeamResults = (teamId: number | null, profile: TeamProfileResponse | null): TeamResult[] => {
    const kbResults = teamId ? kb.teamStates.get(teamId)?.recentResults ?? [] : [];
    if (kbResults.length >= 8) return kbResults;
    if (profile && profile.recentMatches.length > kbResults.length) {
      const myElo = getTeamRating(teamId).elo;
      const seasonCutoff = nowSec - 180 * 86400;
      const seasonList = profile.recentMatches.filter((m) => m.start_time >= seasonCutoff);
      const list = seasonList.length >= 6 ? seasonList : profile.recentMatches.slice(0, 40);
      return list
        .map((m) => {
          const won = m.radiant ? m.radiant_win : !m.radiant_win;
          const oppElo = getTeamRating(m.opposing_team_id || null).elo;
          const sideOffset = m.radiant ? liveRadEloOffset : -liveRadEloOffset;
          const exp = 1 / (1 + Math.pow(10, (oppElo - myElo - sideOffset) / 400));
          return {
            won,
            surprise: (won ? 1 : 0) - exp,
            time: m.start_time,
            isRadiant: m.radiant,
          };
        })
        .reverse();
    }
    return kbResults;
  };

  const rResults = getTeamResults(inputs.radiantTeamId, inputs.radiantProfile);
  const dResults = getTeamResults(inputs.direTeamId, inputs.direProfile);

  const radRating = getTeamRating(inputs.radiantTeamId);
  const direRating = getTeamRating(inputs.direTeamId);
  const radiantElo = radRating.elo;
  const direElo = direRating.elo;
  const radiantRd = radRating.rd;
  const direRd = direRating.rd;
  const ratingUncertainty = Math.min(1, Math.max(0, ((radiantRd + direRd) / 2 - 55) / 165));

  const radiantSeasonWinRate =
    rResults.length > 0
      ? computeDecayedWinRate(rResults, nowSec, 55, 3, refPatch)
      : 0.5;
  const direSeasonWinRate =
    dResults.length > 0
      ? computeDecayedWinRate(dResults, nowSec, 55, 3, refPatch)
      : 0.5;

  const oppAdjFormDiff =
    computeOppAdjForm(rResults, nowSec, 30, 3.5, refPatch) -
    computeOppAdjForm(dResults, nowSec, 30, 3.5, refPatch);
  const tournamentMomentumDiff =
    computeOppAdjForm(rResults, nowSec, 7, 2.5, refPatch) -
    computeOppAdjForm(dResults, nowSec, 7, 2.5, refPatch);

  const radiantSideSplit = computeTeamSideSplit(rResults, nowSec, refPatch, globalRadWr);
  const direSideSplit = computeTeamSideSplit(dResults, nowSec, refPatch, globalRadWr);
  const teamSideAffinityDiff = radiantSideSplit.radiantSideAlpha - direSideSplit.direSideAlpha;

  let h2hMatches = 0;
  let h2hRadiantWins = 0;
  let h2hDireWins = 0;
  let h2hMomentum = 0;
  let inSeriesNet = 0;

  const kbH2hRecs =
    inputs.radiantTeamId && inputs.direTeamId
      ? kb.h2hHistory.get(teamPairKey(inputs.radiantTeamId, inputs.direTeamId)) ?? []
      : [];

  if (kbH2hRecs.length > 0 && inputs.radiantTeamId && inputs.direTeamId) {
    const rIsLower = inputs.radiantTeamId < inputs.direTeamId;
    let weighted = 0;
    let totalW = 0;
    for (const r of kbH2hRecs) {
      const rWon = rIsLower ? r.lowerIdWon : !r.lowerIdWon;
      h2hMatches++;
      if (rWon) h2hRadiantWins++;
      else h2hDireWins++;
      const ageSec = Math.max(0, nowSec - r.time);
      const w = Math.exp(-(ageSec / 86400) / 90);
      weighted += (rWon ? 1 : -1) * w;
      totalW += w;
      if (ageSec <= 4 * 3600) inSeriesNet += rWon ? 1 : -1;
    }
    h2hMomentum = totalW > 0 ? weighted / (totalW + 2.5) : 0;
  } else if (inputs.headToHead && inputs.headToHead.totalMatches > 0) {
    const useSeason = inputs.headToHead.seasonMatches > 0;
    h2hMatches = useSeason ? inputs.headToHead.seasonMatches : inputs.headToHead.totalMatches;
    h2hRadiantWins = useSeason ? inputs.headToHead.seasonTeamAWins : inputs.headToHead.teamAWins;
    h2hDireWins = useSeason ? inputs.headToHead.seasonTeamBWins : inputs.headToHead.teamBWins;
    let weighted = 0;
    let totalW = 0;
    for (const m of inputs.headToHead.matches.slice(0, 15)) {
      const ageSec = Math.max(0, nowSec - m.start_time);
      const w = Math.exp(-(ageSec / 86400) / 90);
      weighted += (m.teamA_won ? 1 : -1) * w;
      totalW += w;
      if (ageSec <= 4 * 3600) inSeriesNet += m.teamA_won ? 1 : -1;
    }
    h2hMomentum = totalW > 0 ? weighted / (totalW + 2.5) : 0;
  }

  const h2hWinRateDiff = smoothRate(h2hRadiantWins, h2hMatches, 0.5, 4) - 0.5;
  const inSeriesMomentum = Math.max(-2, Math.min(2, inSeriesNet)) * 0.5;

  const radHeroes = inputs.radiantSlots.map((s) => s.heroId).filter((id): id is number => id !== null && id > 0);
  const direHeroes = inputs.direSlots.map((s) => s.heroId).filter((id): id is number => id !== null && id > 0);

  const getHeroRate = (id: number) => kb.heroWinRates.get(id) ?? 0.5;
  const avgHeroWr = (ids: number[]) =>
    ids.length > 0 ? ids.reduce((s, id) => s + getHeroRate(id), 0) / ids.length : 0.5;

  // Exact 1:1 parity with walk-forward patch-decayed synergy
  const analyzeTeamSynergy = (heroIds: number[]): { meanDelta: number; pairs: SynergyPairDetail[] } => {
    const pairs: SynergyPairDetail[] = [];
    for (let i = 0; i < heroIds.length; i++) {
      for (let j = i + 1; j < heroIds.length; j++) {
        const heroA = heroIds[i];
        const heroB = heroIds[j];
        const expected = (getHeroRate(heroA) + getHeroRate(heroB)) / 2;
        const st = decayPairStat(kb.allyPairs.get(pairKey(heroA, heroB)), nowSec, refPatch);
        const winRate = st.effGames >= 1.0 ? smoothRate(st.effWins, st.effGames, expected, 6) : expected;
        pairs.push({
          heroA,
          heroB,
          games: st.rawGames,
          winRate,
          expectedWinRate: expected,
          synergyDelta: st.effGames >= 1.0 ? winRate - expected : 0,
        });
      }
    }
    pairs.sort((a, b) => Math.abs(b.synergyDelta) - Math.abs(a.synergyDelta));
    const meanDelta =
      pairs.length > 0 ? pairs.reduce((acc, p) => acc + p.synergyDelta, 0) / pairs.length : 0;
    return { meanDelta, pairs };
  };

  const radSyn = analyzeTeamSynergy(radHeroes);
  const direSyn = analyzeTeamSynergy(direHeroes);

  // Exact 1:1 parity with walk-forward patch-decayed 25-pair counters + hard counter tail
  const counterDetails: CounterPairDetail[] = [];
  let maxRadEdge = 0;
  let maxDireEdge = 0;
  const perHeroSum = new Map<number, number>();
  const perHeroCnt = new Map<number, number>();

  for (const r of radHeroes) {
    const rBase = getHeroRate(r);
    for (const d of direHeroes) {
      const dBase = getHeroRate(d);
      const expected = 0.5 + (rBase - dBase) * 0.5;
      const st = decayPairStat(kb.enemyPairs.get(directedPairKey(r, d)), nowSec, refPatch);
      const radWinRate = st.effGames >= 1.0 ? smoothRate(st.effWins, st.effGames, expected, 6) : expected;
      const delta = st.effGames >= 1.0 ? radWinRate - expected : 0;
      if (delta > maxRadEdge) maxRadEdge = delta;
      if (-delta > maxDireEdge) maxDireEdge = -delta;
      perHeroSum.set(r, (perHeroSum.get(r) ?? 0) + delta);
      perHeroCnt.set(r, (perHeroCnt.get(r) ?? 0) + 1);
      perHeroSum.set(d, (perHeroSum.get(d) ?? 0) - delta);
      perHeroCnt.set(d, (perHeroCnt.get(d) ?? 0) + 1);

      counterDetails.push({
        radiantHero: r,
        direHero: d,
        games: st.rawGames,
        radiantWinRate: radWinRate,
        expectedWinRate: expected,
        advantageDelta: delta,
      });
    }
  }
  counterDetails.sort((a, b) => Math.abs(b.advantageDelta) - Math.abs(a.advantageDelta));
  const counterMatchupDiff =
    counterDetails.length > 0
      ? counterDetails.reduce((acc, c) => acc + c.advantageDelta, 0) / counterDetails.length
      : 0;
  const hardCounterTailDiff = maxRadEdge - maxDireEdge;

  // Draft Order & Composition features (1:1 parity)
  const lpSide = inputs.lastPickSide ?? 'unknown';
  let lastPickLeverageDiff = 0;
  if (lpSide !== 'unknown' && inputs.lastPickHeroId && (perHeroCnt.get(inputs.lastPickHeroId) ?? 0) > 0) {
    const avg = (perHeroSum.get(inputs.lastPickHeroId) ?? 0) / (perHeroCnt.get(inputs.lastPickHeroId) ?? 1);
    const lpEdge = lpSide === 'radiant' ? avg : -avg;
    lastPickLeverageDiff = lpEdge * 4.0;
  }

  const radComp = computeDraftCompositionMetrics(radHeroes, kb.heroMap);
  const direComp = computeDraftCompositionMetrics(direHeroes, kb.heroMap);

  const playerEvaluations: PlayerSlotEvaluation[] = [];

  const evaluateSideSlots = (
    slots: PlayerSlotAssignment[],
    side: 'radiant' | 'dire',
    fallbackElo: number
  ) => {
    let sumElo = 0;
    let sumWR = 0;
    let sumHeroAlpha = 0;
    let sumExp = 0;
    let sumFarmRes = 0;

    slots.forEach((slot, idx) => {
      const dsAcc = slot.accountId ? kb.playerStats.get(slot.accountId) : undefined;

      let overallGames = 0;
      let overallWinRate = 0.5;
      let heroGames = 0;
      let heroWinRate = slot.heroId ? getHeroRate(slot.heroId) : 0.5;
      let heroAlpha = 0;
      let avgKda = 3.0;
      let avgGpm = 450;
      let avgXpm = 500;
      let farmResidual = 0;
      let playerElo = fallbackElo;
      let source: PlayerSlotEvaluation['source'] = 'meta-baseline';

      if (dsAcc && dsAcc.games > 0) {
        overallGames = dsAcc.games;
        overallWinRate = smoothRate(dsAcc.wins, dsAcc.games, 0.5, 7);
        const dsHero = slot.heroId ? dsAcc.heroStats.get(slot.heroId) : undefined;
        heroGames = dsHero?.games ?? 0;
        heroWinRate = dsHero ? smoothRate(dsHero.wins, dsHero.games, overallWinRate, 5) : overallWinRate;
        heroAlpha = heroWinRate - overallWinRate;
        avgKda = dsAcc.totalKda / dsAcc.games;
        avgGpm = dsAcc.totalGpm / dsAcc.games;
        avgXpm = dsAcc.totalXpm / dsAcc.games;
        farmResidual = dsAcc.totalFarmResidual / dsAcc.games;
        playerElo = dsAcc.elo;
        source = 'season-dataset';
      }

      playerEvaluations.push({
        side,
        slotIndex: idx,
        accountId: slot.accountId,
        playerName: slot.playerName || `Pos ${idx + 1}`,
        heroId: slot.heroId,
        overallWinRate,
        overallGames,
        heroWinRate,
        heroAlpha,
        heroGames,
        avgKda,
        avgGpm,
        avgXpm,
        source,
      });

      sumElo += playerElo;
      sumWR += overallWinRate;
      sumHeroAlpha += heroAlpha;
      sumExp += Math.log1p(heroGames);
      sumFarmRes += farmResidual;
    });

    const n = Math.max(1, slots.length);
    return {
      avgElo: sumElo / n,
      overallWR: sumWR / n,
      heroAlpha: sumHeroAlpha / n,
      heroExp: sumExp / n,
      farmResidual: sumFarmRes / n,
    };
  };

  const rP = evaluateSideSlots(inputs.radiantSlots, 'radiant', radiantElo);
  const dP = evaluateSideSlots(inputs.direSlots, 'dire', direElo);

  const featureMap: Record<FeatureKey, number> = {
    teamEloDiff: (radiantElo - direElo) / 400,
    playerEloDiff: (rP.avgElo - dP.avgElo) / 400,
    oppAdjFormDiff,
    tournamentMomentumDiff,
    teamSideAffinityDiff,
    h2hWinRateDiff,
    h2hMomentum,
    inSeriesMomentum,
    patchHeroWinDiff: avgHeroWr(radHeroes) - avgHeroWr(direHeroes),
    synergyDiff: radSyn.meanDelta - direSyn.meanDelta,
    counterMatchupDiff,
    hardCounterTailDiff,
    lastPickLeverageDiff,
    draftScalingDiff: radComp.scaling - direComp.scaling,
    draftControlDiff: radComp.control - direComp.control,
    draftRangeBalanceDiff: radComp.rangeBalance - direComp.rangeBalance,
    playerOverallWinDiff: rP.overallWR - dP.overallWR,
    playerHeroAlphaDiff: rP.heroAlpha - dP.heroAlpha,
    playerHeroExpDiff: rP.heroExp - dP.heroExp,
    playerFarmPaceDiff: (rP.farmResidual - dP.farmResidual) / 220,
  };

  return {
    featureVector: FEATURE_KEYS.map((k) => featureMap[k]),
    featureMap,
    ratingUncertainty,
    radiantSynergyPairs: radSyn.pairs,
    direSynergyPairs: direSyn.pairs,
    topCounters: counterDetails.slice(0, 10),
    playerEvaluations,
    teamSummary: {
      radiantElo,
      direElo,
      radiantRd,
      direRd,
      radiantSeasonWinRate,
      direSeasonWinRate,
      radiantSideSplit,
      direSideSplit,
      mapSideStats: kb.mapSideStats,
      h2hMatches,
      h2hRadiantWins,
      h2hDireWins,
    },
  };
}

export function getHeroSynergyReport(
  heroId: number,
  kb: SeasonKnowledgeBase,
  liveMatchups?: HeroMatchupEntry[]
): {
  bestAllies: Array<{ hero: HeroStat; games: number; winRate: number; synergyDelta: number }>;
  worstAllies: Array<{ hero: HeroStat; games: number; winRate: number; synergyDelta: number }>;
  bestMatchups: Array<{ hero: HeroStat; games: number; winRate: number; advantageDelta: number }>;
  hardestCounters: Array<{ hero: HeroStat; games: number; winRate: number; advantageDelta: number }>;
} {
  const heroBase = kb.heroWinRates.get(heroId) ?? 0.5;
  const refNow = kb.latestMatchTime || Math.floor(Date.now() / 1000);
  const refPatch = kb.latestPatchId;
  const allies: Array<{ hero: HeroStat; games: number; winRate: number; synergyDelta: number }> = [];
  const enemies: Array<{ hero: HeroStat; games: number; winRate: number; advantageDelta: number }> = [];

  for (const [otherId, otherHero] of kb.heroMap.entries()) {
    if (otherId === heroId) continue;
    const otherBase = kb.heroWinRates.get(otherId) ?? 0.5;

    const allyStat = decayPairStat(kb.allyPairs.get(pairKey(heroId, otherId)), refNow, refPatch);
    if (allyStat.rawGames >= 2) {
      const expected = (heroBase + otherBase) / 2;
      const wr = smoothRate(allyStat.effWins, allyStat.effGames, expected, 5);
      allies.push({
        hero: otherHero,
        games: allyStat.rawGames,
        winRate: wr,
        synergyDelta: wr - expected,
      });
    }

    const dsEnemy = decayPairStat(kb.enemyPairs.get(directedPairKey(heroId, otherId)), refNow, refPatch);
    const liveEnemy = liveMatchups?.find((m) => m.hero_id === otherId);
    const totalGames = dsEnemy.rawGames + (liveEnemy?.games_played ?? 0);
    if (totalGames >= 3) {
      const expected = 0.5 + (heroBase - otherBase) * 0.5;
      const totalEffWins = dsEnemy.effWins + (liveEnemy?.wins ?? 0);
      const totalEffGames = dsEnemy.effGames + (liveEnemy?.games_played ?? 0);
      const wr = smoothRate(totalEffWins, totalEffGames, expected, 10);
      enemies.push({
        hero: otherHero,
        games: totalGames,
        winRate: wr,
        advantageDelta: wr - expected,
      });
    }
  }

  const bestAllies = [...allies].sort((a, b) => b.synergyDelta - a.synergyDelta).slice(0, 8);
  const worstAllies = [...allies].sort((a, b) => a.synergyDelta - b.synergyDelta).slice(0, 8);
  const bestMatchups = [...enemies].sort((a, b) => b.advantageDelta - a.advantageDelta).slice(0, 8);
  const hardestCounters = [...enemies].sort((a, b) => a.advantageDelta - b.advantageDelta).slice(0, 8);

  return { bestAllies, worstAllies, bestMatchups, hardestCounters };
}
