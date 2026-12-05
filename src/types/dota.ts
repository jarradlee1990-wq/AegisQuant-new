export interface HeroStat {
  id: number;
  name: string;
  localized_name: string;
  primary_attr: 'str' | 'agi' | 'int' | 'all';
  attack_type: 'Melee' | 'Ranged';
  roles: string[];
  img: string;
  icon: string;
  pro_pick: number;
  pro_win: number;
  pro_ban: number;
  immortal_pick: number;
  immortal_win: number;
}

export interface ProTeam {
  team_id: number;
  rating: number;
  wins: number;
  losses: number;
  last_match_time: number;
  name: string;
  tag: string;
  logo_url: string | null;
}

export interface ProMatchPlayer {
  account_id: number | null;
  hero_id: number;
  player_slot: number;
  kills: number;
  deaths: number;
  assists: number;
  gold_per_min: number;
  xp_per_min: number;
  name?: string;
}

export interface PickBan {
  is_pick: boolean;
  hero_id: number;
  team: number; // 0 = Radiant, 1 = Dire
  order: number;
}

export interface ProMatchRecord {
  match_id: number;
  start_time: number;
  duration: number;
  radiant_win: boolean;
  radiant_team_id: number;
  dire_team_id: number;
  radiant_name: string;
  dire_name: string;
  league_name: string;
  league_tier?: string;
  patch?: number;
  patch_name?: string;
  radiant_heroes: number[];
  dire_heroes: number[];
  picks_bans?: PickBan[];
  players: ProMatchPlayer[];
  isSyntheticId?: boolean;
}

export interface TeamPlayerInfo {
  account_id: number;
  name: string;
  games_played: number;
  wins: number;
  is_current_team_member: boolean;
}

export interface TeamMatchSummary {
  match_id: number;
  radiant_win: boolean;
  radiant: boolean;
  duration: number;
  start_time: number;
  league_name: string;
  opposing_team_id: number;
  opposing_team_name: string;
  opposing_team_logo: string | null;
}

export interface TeamHeroStat {
  hero_id: number;
  localized_name: string;
  games_played: number;
  wins: number;
}

export interface TeamProfileResponse {
  team_id: number;
  players: TeamPlayerInfo[];
  recentMatches: TeamMatchSummary[];
  heroes: TeamHeroStat[];
}

export interface HeadToHeadMatch {
  match_id: number;
  start_time: number;
  duration: number;
  league_name: string;
  teamA_won: boolean;
  teamA_was_radiant: boolean;
}

export interface HeadToHeadResponse {
  teamAId: number;
  teamBId: number;
  seasonWindowDays: number;
  totalMatches: number;
  teamAWins: number;
  teamBWins: number;
  seasonMatches: number;
  seasonTeamAWins: number;
  seasonTeamBWins: number;
  matches: HeadToHeadMatch[];
}

export interface PlayerHeroRecord {
  hero_id: number;
  games: number;
  win: number;
  last_played: number;
}

export interface PlayerPerformanceResponse {
  account_id: number;
  seasonWins: number;
  seasonLosses: number;
  heroes: PlayerHeroRecord[];
}

export interface HeroMatchupEntry {
  hero_id: number;
  games_played: number;
  wins: number;
}

export interface BootstrapPayload {
  heroes: HeroStat[];
  teams: ProTeam[];
  proPlayerNames: Record<number, string>;
  matches: ProMatchRecord[];
  fetchedAt: number;
  source: string;
}

export type FeatureGroup =
  | 'Team & H2H'
  | 'Hero Meta & Synergy'
  | 'Draft & Composition'
  | 'Player History';

export type FeatureKey =
  | 'teamEloDiff'
  | 'playerEloDiff'
  | 'oppAdjFormDiff'
  | 'tournamentMomentumDiff'
  | 'teamSideAffinityDiff'
  | 'h2hWinRateDiff'
  | 'h2hMomentum'
  | 'inSeriesMomentum'
  | 'patchHeroWinDiff'
  | 'synergyDiff'
  | 'counterMatchupDiff'
  | 'hardCounterTailDiff'
  | 'lastPickLeverageDiff'
  | 'draftScalingDiff'
  | 'draftControlDiff'
  | 'draftRangeBalanceDiff'
  | 'playerOverallWinDiff'
  | 'playerHeroAlphaDiff'
  | 'playerHeroExpDiff'
  | 'playerFarmPaceDiff';

export interface FeatureDefinition {
  key: FeatureKey;
  label: string;
  group: FeatureGroup;
  description: string;
}

export interface PatchSideSummary {
  patchId: number;
  patchName: string;
  games: number;
  radiantWins: number;
  radiantWinRate: number;
}

export interface MapSideStats {
  currentPatchId: number | null;
  currentPatchName: string;
  currentPatchGames: number;
  currentPatchRadiantWins: number;
  currentPatchRadiantWinRate: number;
  currentPatchSmoothedRadiantWinRate: number;
  overallGames: number;
  overallRadiantWins: number;
  overallRadiantWinRate: number;
  favoredSide: 'Radiant' | 'Dire' | 'Even';
  radiantEloOffset: number;
  patchBreakdown: PatchSideSummary[];
}

export interface TeamSideSplit {
  radiantGames: number;
  radiantWins: number;
  radiantWinRate: number;
  direGames: number;
  direWins: number;
  direWinRate: number;
  radiantSideAlpha: number;
  direSideAlpha: number;
}

export interface TrainingSample {
  match_id: number;
  start_time: number;
  radiant_name: string;
  dire_name: string;
  league_name: string;
  league_tier?: string;
  patch?: number;
  patch_name?: string;
  radiant_win: number; // 1 or 0
  features: number[];
  rawFeatureMap: Record<FeatureKey, number>;
  ratingUncertainty: number; // Combined Glicko RD normalized [0..1]
  lastPickSide: 'radiant' | 'dire' | 'unknown';
}

export interface HyperParameters {
  hidden1: number;
  hidden2: number;
  learningRate: number;
  epochs: number;
  l2Lambda: number;
  batchSize: number;
  validationRatio: number;
  ensembleSize: number;
  gbdtTrees: number;
  gbdtMaxDepth: number;
  gbdtLearningRate: number;
  cvFolds: number;
  burnInRatio: number;
}

export interface EpochMetrics {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  trainAcc: number;
  valAcc: number;
  stage?: string;
}

export interface CalibrationBin {
  bucketLabel: string;
  meanPredicted: number;
  actualWinRate: number;
  count: number;
}

export interface BacktestPrediction {
  match_id: number;
  start_time: number;
  radiant_name: string;
  dire_name: string;
  league_name: string;
  actualRadiantWin: boolean;
  predictedRadiantProb: number;
  correct: boolean;
  brierError: number;
  split: 'train' | 'val';
}

export interface FeatureImportanceItem {
  key: FeatureKey;
  label: string;
  group: FeatureGroup;
  importance: number; // normalized 0..100
  direction: number; // signed sensitivity
}

export interface BaseModelMetrics {
  key: 'logistic' | 'gbdt' | 'neural' | 'stacked';
  label: string;
  oofLogLoss: number;
  oofBrier: number;
  oofAcc: number;
  oofRocAuc: number;
  stackWeight: number;
}

export interface EnsemblePredictionDetail {
  radiantProb: number;
  logisticProb: number;
  gbdtProb: number;
  neuralProb: number;
  ensembleStd: number; // Cross-model + bagged epistemic uncertainty (probability std)
  draftResidualLogit: number;
}

export interface TrainedModelSummary {
  hyperParams: HyperParameters;
  trainCount: number;
  valCount: number;
  burnInCount: number;
  productionTrainCount: number;
  oofCount: number;
  cvFolds: number;
  finalTrainLoss: number;
  finalValLoss: number;
  rawValLoss: number;
  finalTrainAcc: number;
  finalValAcc: number;
  brierScore: number;
  rocAuc: number;
  calibrationTemp: number;
  calibrationBias: number;
  ensembleSize: number;
  stackWeights: {
    logistic: number;
    gbdt: number;
    neural: number;
  };
  baseModels: BaseModelMetrics[];
  history: EpochMetrics[];
  calibration: CalibrationBin[];
  featureImportances: FeatureImportanceItem[];
  backtest: BacktestPrediction[];
  trainedAt: number;
}

export interface SynergyPairDetail {
  heroA: number;
  heroB: number;
  games: number;
  winRate: number;
  expectedWinRate: number;
  synergyDelta: number; // winRate - expectedWinRate
}

export interface CounterPairDetail {
  radiantHero: number;
  direHero: number;
  games: number;
  radiantWinRate: number;
  expectedWinRate: number;
  advantageDelta: number;
}

export interface PlayerSlotAssignment {
  accountId: number | null;
  playerName: string;
  heroId: number | null;
}

export interface PlayerSlotEvaluation {
  side: 'radiant' | 'dire';
  slotIndex: number;
  accountId: number | null;
  playerName: string;
  heroId: number | null;
  overallWinRate: number;
  overallGames: number;
  heroWinRate: number;
  heroAlpha: number; // Hero WR minus player baseline WR
  heroGames: number;
  avgKda: number;
  avgGpm: number;
  avgXpm: number;
  source: 'opendota-live' | 'season-dataset' | 'meta-baseline';
}

export interface PredictionAttribution {
  group:
    | 'Team Glicko & Form'
    | 'Head-to-Head & Series'
    | 'Time-Decayed Counters & Synergy'
    | 'Draft Order & Composition'
    | 'Player & Hero Alpha';
  deltaPct: number; // contribution in percentage points toward Radiant win prob
  detail: string;
}

export interface LivePredictionResult {
  radiantWinProb: number;
  direWinProb: number;
  logisticProb: number;
  gbdtProb: number;
  neuralProb: number;
  ensembleStd: number;
  ratingUncertainty: number;
  confidence: 'Low' | 'Moderate' | 'High';
  features: Record<FeatureKey, number>;
  attributions: PredictionAttribution[];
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
}

export interface PolymarketMarketLine {
  id: string;
  question: string;
  label: string; // e.g., "Match Winner", "Game 1 Winner"
  marketType: 'series' | 'map';
  outcomes: [string, string];
  prices: [number, number]; // 0..1 share price
  clobTokenIds?: [string, string];
  bestBid: number | null;
  bestAsk: number | null;
  volume: number;
  liquidity: number;
  gameStartTime: string | null;
  takerFeeRate?: number; // Polymarket parabolic feeSchedule.rate (e.g. 0.05 for sports_fees_v3)
  feeExponent?: number; // Polymarket feeSchedule.exponent (default 1)
}

export interface PolymarketEvent {
  id: string;
  slug: string;
  title: string;
  startTime: string | null;
  endDate: string | null;
  markets: PolymarketMarketLine[];
}

export interface LiveOpenDotaPlayer {
  account_id: number | null;
  hero_id: number;
  team: number; // 0 = Radiant, 1 = Dire
  name: string;
}

export interface LiveOpenDotaMatch {
  match_id: string;
  league_id: number;
  radiant_team_id: number;
  dire_team_id: number;
  radiant_name: string;
  dire_name: string;
  radiant_score: number;
  dire_score: number;
  radiant_lead: number;
  game_time: number;
  spectators: number;
  average_mmr: number;
  players: LiveOpenDotaPlayer[];
  source?: 'Hawk.live' | 'OpenDota';
  map_number?: number;
  league_name?: string;
  best_of?: number;
  series_score?: string;
  hawk_draft_clock?: number | null;
  ban_count?: number | null;
  radiant_side_confirmed?: boolean;
}

export interface SelectedPolymarketOdds {
  eventTitle: string;
  marketLabel: string;
  marketType: 'series' | 'map';
  radiantTeamLabel: string;
  direTeamLabel: string;
  radiantPrice: number; // 0..1
  direPrice: number; // 0..1
  liquidity: number;
  volume: number;
}

export interface BettingRiskSettings {
  marketAnchorWeight: number; // 0..0.7 shrinkage toward market odds in anchored-full mode
  draftResidualBeta: number; // Shrunk draft-residual multiplier (default 0.55 prior, or OOF-learned)
  minEvPct: number; // minimum EV % above spread + fees
  minSharePrice: number; // minimum share price (e.g., 0.30 = 30c) to block lottery longshots
  kellyMultiplier: number; // e.g., 0.25 = 1/4-Kelly, 0.125 = 1/8-Kelly
  maxStakePct: number; // max % of bankroll per single bet (e.g., 8%)
  uncertaintyThrottle: number; // Epistemic uncertainty penalty strength (0..3, default 1.5)
  takerFeePct: number; // Legacy flat fee % (used when takerFeeRate is not specified)
  takerFeeRate?: number; // Polymarket parabolic taker fee coefficient (e.g. 0.05 -> fee = rate * p * (1-p))
  feeExponent?: number; // Polymarket fee exponent (default 1)
}

export interface PolymarketHistoricalMapPrice {
  match_id: number;
  gameNum: number;
  seriesSize: number;
  marketQuestion: string;
  stage?: string;
  isGame3ViaSeries: boolean;
  preDraftRadMid: number | null;
  postDraftRadMid: number | null;
  hornTimestamp?: number | null;
  draftMinutes?: number | null;
  timingMethod?: 'clob-horn' | 'fallback';
}

export interface PolymarketArchiveEntry {
  outcomes: [string, string];
  startSec: number;
  title: string;
}

export interface ForwardOrderbookSideSnapshot {
  tokenId: string | null;
  bestBid: number | null;
  bestAsk: number;
  topAskSizeUsd: number | null;
  askDepth1cUsd: number | null;
  totalAskDepthUsd?: number | null;
  vwapAsk: number;
  levelsUsed: number;
  filledFully?: boolean;
  lastTradePrice?: number | null;
  bookTimestamp?: number | null;
  source: 'clob-l2' | 'gamma-bbo' | 'mid-fallback';
}

export interface ForwardEntryConfigSnapshot {
  minEvPct: number;
  kellyMultiplier: number;
  maxStakePct: number;
  takerFeeRate: number;
  feeExponent: number;
  freezeModel: boolean;
}

export interface DraftPriceTrajectory {
  pick7MidRad: number | null;
  pick7At: number | null;
  pick8MidRad: number | null;
  pick8At: number | null;
  pick9MidRad: number | null;
  pick9At: number | null;
  pick10MidRad: number;
  pick10At: number;
  drift7to10Cents: number | null;
  drift8to10Cents: number | null;
  drift9to10Cents: number | null;
  draftSeconds7to10: number | null;
}

export interface PricePathSnapshot {
  ts_iso: string;
  match_key: string;
  map_number: number | null;
  radiant_name: string;
  dire_name: string;
  team_for_mid: string;
  radiant_side_confirmed?: boolean;
  polymarket_market_id: string;
  snapshot_stage: 'pre_draft' | 'pick' | 'post_pick10';
  post_pick10_sec: number | null;
  picked_count: number;
  ban_count: number | null;
  rad_heroes: number[];
  dire_heroes: number[];
  hawk_draft_clock: number | null;
  pm_seen_at: string | null;
  rad_bid: number | null;
  rad_ask: number | null;
  dire_bid: number | null;
  dire_ask: number | null;
  mid_rad: number | null;
  rad_depth_1c_usd: number | null;
  dire_depth_1c_usd: number | null;
  last_trade_price: number | null;
  last_trade_ts: number | null;
  residual_logit_at_pick10: number | null;
}

export type ShadowVariantId = 'S1' | 'S2' | 'S3' | 'S4';

export interface ShadowBetResult {
  side: 'Radiant' | 'Dire' | 'Pass';
  price: number | null;
  effectiveCost: number | null;
  modelProb: number | null;
  evPct: number | null;
  skipReason: string | null;
  stakeUsd: number;
  won: boolean | null;
  pnlUsd: number;
}

export type ShadowBetsMap = Record<ShadowVariantId, ShadowBetResult>;

export interface ShadowPartialS2Map {
  pick8: ShadowBetResult | null;
  pick9: ShadowBetResult | null;
}

export interface ShadowVariantStats {
  id: ShadowVariantId | 'S2_p8' | 'S2_p9';
  label: string;
  probabilityRule: string;
  priceRule: string;
  thresholdRule: string;
  totalEvaluated: number;
  betsPlaced: number;
  betsPending: number;
  betsSettled: number;
  betsWon: number;
  betsLost: number;
  skippedCount: number;
  winRatePct: number;
  totalStakedUsd: number;
  totalPnlUsd: number;
  meanPnlUsd: number;
  roiPct: number;
  stdErrorUsd: number | null;
  tStat: number | null;
  avgEvPct: number | null;
  exploratory?: boolean;
}

export interface ForwardLedgerEntry {
  id: string;
  stableKey: string;
  capturedAt: number; // unix ms when Pick 10 locked and snapshot was frozen
  gameTimeAtCapture: number; // in-game seconds when frozen
  liveSource: 'Hawk.live' | 'OpenDota';
  matchId: string;
  leagueName: string;
  mapNumber: number | null;
  seriesScore: string | null;
  radiantTeamId: number;
  direTeamId: number;
  radiantName: string;
  direName: string;
  radiantHeroes: number[];
  direHeroes: number[];
  polymarketEventTitle: string;
  polymarketMarketLabel: string;
  polymarketMarketId: string;
  polymarketSwapped: boolean;
  marketMidRad: number;
  marketMidDire: number;
  l2MidRad?: number | null; // Clean L2 orderbook midpoint used as both model anchor & Brier/log-loss benchmark
  l2MidDire?: number | null;
  draftPriceTrajectory?: DraftPriceTrajectory | null;
  radiantBook: ForwardOrderbookSideSnapshot;
  direBook: ForwardOrderbookSideSnapshot;
  takerFeeRate?: number;
  feeExponent?: number;
  feeUsd?: number;
  configSnapshot?: ForwardEntryConfigSnapshot;
  modelVersionTag: string;
  modelTrainedAt: number | null;
  modelPatchName: string;
  modelTrainingCount: number;
  appliedDraftBeta: number;
  rawModelRadProb: number;
  anchoredRadProb: number;
  draftResidualLogit: number;
  logisticProb: number;
  gbdtProb: number;
  neuralProb: number;
  ensembleStd: number;
  recommendation: 'Buy Radiant' | 'Buy Dire' | 'No Edge (Pass)';
  passReason: string | null;
  pickSide: 'Radiant' | 'Dire' | 'Pass';
  pickTeam: string;
  evPct: number;
  edgePct: number;
  kellyPct: number;
  intendedStakeUsd: number;
  fillPrice: number | null;
  marketMidForPick: number | null;
  slippageCents: number | null;
  spreadCents: number | null;
  topBookDepthUsd: number | null;
  status: 'pending' | 'settled' | 'void';
  actualRadiantWin: boolean | null;
  settledAt: number | null;
  settledMatchId: number | null;
  settlementMethod:
    | 'polymarket-resolution'
    | 'match-id'
    | 'hero-team-match'
    | 'expired-void'
    | null;
  settlementDisagreement?: string | null;
  won: boolean | null;
  pnlUsd: number;
  bankrollBefore: number;
  bankrollAfter: number;
  shadowBets?: ShadowBetsMap | null;
  shadowPartialS2?: ShadowPartialS2Map | null;
}

export interface ForwardLedgerConfig {
  enabled: boolean;
  freezeModel: boolean;
  startingBankroll: number;
  pollIntervalSec: number;
  retrainIntervalHours: number;
  minEvPct: number;
  kellyMultiplier: number;
  maxStakePct: number;
}

export interface ForwardModelState {
  ready: boolean;
  training: boolean;
  trainedAt: number | null;
  trainingMatchCount: number;
  patchName: string;
  oofAcc: number;
  oofLogLoss: number;
  oofRocAuc: number;
  learnedBeta: number;
  modelVersionTag: string;
  lastError: string | null;
}

export interface ForwardWorkerRuntime {
  startedAt: number;
  lastScanAt: number | null;
  lastSettleAt: number | null;
  scansCompleted: number;
  activeLiveCount: number;
  activePolymarketDraftCount: number;
  lastScanNote: string;
  ledgerFilePath: string;
  openDotaRemainingDay?: number | null;
  openDotaRateLimited?: boolean;
  dataSource?: string;
  adminProtected?: boolean;
  draftPollIntervalSec?: number;
  idlePollIntervalSec?: number;
  currentPollIntervalSec?: number;
  pricePathCount?: number;
  pricePathFilePath?: string;
}

export interface ForwardLedgerStats {
  totalCaptured: number;
  pendingCount: number;
  settledMapsCount: number;
  voidCount: number;
  betsPlacedTotal: number;
  betsPending: number;
  betsSettled: number;
  betsWon: number;
  betsLost: number;
  winRatePct: number;
  currentBankroll: number;
  netPnlUsd: number;
  netReturnPct: number;
  totalStakedUsd: number;
  maxDrawdownPct: number;
  avgSlippageCents: number | null;
  avgAskDepth1cUsd: number | null;
  l2CaptureRatePct: number;
  brierSkillScore: number;
  brierPValue: number;
  roiPValue: number;
  sharpeRatio: number;
  expectedEvPct: number;
  realizedRoiPct: number;
  modelLogLoss: number;
  marketLogLoss: number;
}

export interface ForwardEquityPoint {
  idx: number;
  label: string;
  capturedAt: number;
  bankroll: number;
  pnl: number;
  cumulativePnl: number;
  expectedPnl: number;
  expectedBankroll: number;
  stakeUsd: number;
  pickTeam: string;
  fillPrice: number | null;
  evPct: number;
  won: boolean | null;
  matchup: string;
}

export interface ForwardLedgerResponse {
  config: ForwardLedgerConfig;
  modelState: ForwardModelState;
  runtime: ForwardWorkerRuntime;
  stats: ForwardLedgerStats;
  equityCurve: ForwardEquityPoint[];
  entries: ForwardLedgerEntry[];
  heroNames: Record<number, string>;
  shadowStats?: ShadowVariantStats[];
  shadowPartialStats?: ShadowVariantStats[];
}

export interface GameBoardHeroMeta {
  id: number;
  localized_name: string;
  primary_attr: 'str' | 'agi' | 'int' | 'all';
  roles: string[];
  img: string;
}

export interface GameBoardLiveItem {
  id: string;
  matchId: string;
  source: 'Hawk.live' | 'OpenDota' | 'Forward Ledger';
  leagueName: string;
  mapNumber: number | null;
  seriesScore: string | null;
  bestOf: number | null;
  gameTime: number;
  radiantTeamId: number;
  direTeamId: number;
  radiantName: string;
  direName: string;
  radiantScore: number;
  direScore: number;
  radiantLead: number;
  radiantHeroes: number[];
  direHeroes: number[];
  radiantPlayers: Array<{ accountId: number | null; name: string; heroId: number }>;
  direPlayers: Array<{ accountId: number | null; name: string; heroId: number }>;
  pickedCount: number;
  polymarketEventTitle: string;
  polymarketMarketLabel: string;
  polymarketMarketId: string;
  marketType: 'map' | 'series';
  marketMidRad: number;
  marketMidDire: number;
  radTokenId: string | null;
  direTokenId: string | null;
  radBestBid: number | null;
  radBestAsk: number | null;
  direBestBid: number | null;
  direBestAsk: number | null;
  takerFeeRate?: number;
  feeExponent?: number;
  liquidity: number;
  volume: number;
  quickModelRadProb: number | null;
  quickRecommendation: 'Buy Radiant' | 'Buy Dire' | 'No Edge (Pass)' | null;
  quickEvPct: number | null;
}

export interface GameBoardUpcomingItem {
  id: string;
  eventId: string;
  eventTitle: string;
  startTime: string | null;
  teamAName: string;
  teamBName: string;
  teamAId: number;
  teamBId: number;
  teamAElo: number;
  teamBElo: number;
  teamAWinRate: number;
  teamBWinRate: number;
  preDraftTeamAProb: number;
  markets: Array<{
    id: string;
    label: string;
    marketType: 'map' | 'series';
    priceA: number;
    priceB: number;
    tokenA: string | null;
    tokenB: string | null;
    bestBidA: number | null;
    bestAskA: number | null;
    takerFeeRate?: number;
    feeExponent?: number;
    liquidity: number;
    volume: number;
  }>;
  totalLiquidity: number;
  totalVolume: number;
}

export interface GameBoardResponse {
  fetchedAt: number;
  modelReady: boolean;
  modelVersionTag: string;
  patchName: string;
  learnedBeta: number;
  mapSideStats: MapSideStats | null;
  liveGames: GameBoardLiveItem[];
  upcomingGames: GameBoardUpcomingItem[];
  heroes: GameBoardHeroMeta[];
  dataSource?: string;
}

export interface GameEvaluationRequest {
  radiantTeamId?: number | null;
  direTeamId?: number | null;
  radiantName: string;
  direName: string;
  radiantHeroes: number[];
  direHeroes: number[];
  radiantPlayers?: Array<{ accountId: number | null; name: string; heroId: number }>;
  direPlayers?: Array<{ accountId: number | null; name: string; heroId: number }>;
  marketType?: 'map' | 'series';
  marketMidRad?: number;
  marketMidDire?: number;
  radTokenId?: string | null;
  direTokenId?: string | null;
  radBestBid?: number | null;
  radBestAsk?: number | null;
  direBestBid?: number | null;
  direBestAsk?: number | null;
  takerFeeRate?: number;
  feeExponent?: number;
  bankrollUsd?: number;
  isLive?: boolean;
  isCustomDraft?: boolean;
  gameTime?: number;
  cachedStaticModel?: {
    rawModelRadProb: number;
    logisticProb: number;
    gbdtProb: number;
    neuralProb: number;
    ensembleStd: number;
    ratingUncertainty: number;
    draftResidualLogit: number;
  };
}

export interface GameEvaluationResponse {
  evaluatedAt: number;
  modelVersionTag: string;
  patchName: string;
  appliedDraftBeta: number;
  hasFullDraft: boolean;
  isTradeableSignal: boolean;
  displayOnlyReason: string | null;
  takerFeeRate: number;
  radiantTeamId: number | null;
  direTeamId: number | null;
  radiantName: string;
  direName: string;
  rawModelRadProb: number;
  rawModelDireProb: number;
  anchoredRadProb: number;
  anchoredDireProb: number;
  logisticProb: number;
  gbdtProb: number;
  neuralProb: number;
  ensembleStd: number;
  ratingUncertainty: number;
  draftResidualLogit: number;
  confidence: 'Low' | 'Moderate' | 'High';
  radiantBook: ForwardOrderbookSideSnapshot;
  direBook: ForwardOrderbookSideSnapshot;
  marketMidRad: number;
  marketMidDire: number;
  recommendation: 'Buy Radiant' | 'Buy Dire' | 'No Edge (Pass)';
  passReason: string | null;
  bestEvPct: number;
  radiantEvPct: number;
  direEvPct: number;
  radiantEdgePct: number;
  direEdgePct: number;
  radiantKellyPct: number;
  direKellyPct: number;
  recommendedStakeUsd: number;
  attributions: PredictionAttribution[];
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
}


