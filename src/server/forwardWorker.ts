import fs from 'node:fs/promises';
import path from 'node:path';
import {
  computeBacktestStatisticalDiagnostics,
  computePolymarketEffectiveCost,
  DEFAULT_RISK_SETTINGS,
  evaluatePolymarketOdds,
  findMatchingPolymarketEvent,
  fitWalkForwardDraftBeta,
  matchProTeamByName,
  normalizeTeamName,
  teamNamesMatch,
} from '../ml/evMath';
import {
  buildLiveMatchFeatures,
  buildTrainingDatasetAndKnowledgeBase,
  type SeasonKnowledgeBase,
} from '../ml/featureEngine';
import { DEFAULT_HYPERPARAMS, DotaMatchNeuralNet } from '../ml/neuralNet';
import type {
  BettingRiskSettings,
  DraftPriceTrajectory,
  ForwardEquityPoint,
  ForwardLedgerConfig,
  ForwardLedgerEntry,
  ForwardLedgerResponse,
  ForwardLedgerStats,
  ForwardModelState,
  ForwardOrderbookSideSnapshot,
  ForwardWorkerRuntime,
  GameBoardHeroMeta,
  GameBoardLiveItem,
  GameBoardResponse,
  GameBoardUpcomingItem,
  GameEvaluationRequest,
  GameEvaluationResponse,
  HeroStat,
  LiveOpenDotaMatch,
  PlayerSlotAssignment,
  PolymarketEvent,
  PricePathSnapshot,
  ProMatchRecord,
  ProTeam,
  ShadowBetResult,
} from '../types/dota';
import {
  computeShadowVariantStats,
  evaluatePartialShadowS2,
  evaluateShadowVariants,
  PRICE_PATH_POST_OFFSETS_SEC,
  PricePathLogger,
  type PricePathMapTracker,
  settleShadowBetsOnEntry,
} from './shadowAndPricePath';

const POLYMARKET_CLOB_URL = 'https://clob.polymarket.com';
const TOKEN_ID_RE = /^[0-9a-zA-Z_-]{1,128}$/;

function isRealOpenDotaMatchRecord(m: ProMatchRecord): boolean {
  if (m.isSyntheticId) return false;
  if (!Number.isFinite(m.match_id) || m.match_id <= 0) return false;
  // Legacy synthetic Hawk.live IDs were encoded as 9_000_000_000 + hawkId (~9_000_2xx_xxx),
  // whereas real Dota 2 OpenDota match IDs in late 2026 are > 9_050_000_000 (or < 9_000_000_000).
  if (m.match_id >= 9_000_000_000 && m.match_id < 9_010_000_000) return false;
  return true;
}

function isSyntheticMatchIdValue(id: number | null | undefined): boolean {
  return typeof id === 'number' && id >= 9_000_000_000 && id < 9_010_000_000;
}

interface PersistedForwardLedger {
  version: number;
  config: ForwardLedgerConfig;
  entries: ForwardLedgerEntry[];
}

export interface ForwardWorkerDeps {
  fetchBootstrapCore: (
    limit: number,
    forceRefresh: boolean
  ) => Promise<{
    heroes: HeroStat[];
    teams: ProTeam[];
    matches: ProMatchRecord[];
  }>;
  fetchRecentProMatches: (limit: number, forceRefresh: boolean) => Promise<ProMatchRecord[]>;
  fetchMatchById: (matchId: number) => Promise<ProMatchRecord | null>;
  fetchLiveMatches: (
    forceRefresh: boolean,
    isPrioritySeries?: (team1Name: string, team2Name: string) => boolean
  ) => Promise<LiveOpenDotaMatch[]>;
  fetchPolymarketEvents: (forceRefresh: boolean) => Promise<PolymarketEvent[]>;
  fetchPolymarketMarketResolution: (marketId: string) => Promise<{
    resolved: boolean;
    outcome0Won: boolean | null;
    closed: boolean;
    umaResolutionStatus: string | null;
  }>;
  getOpenDotaQuotaStatus: () => { remainingDay: number | null; rateLimited: boolean };
  isAdminProtected: () => boolean;
}

interface ParsedBookLevel {
  price: number;
  size: number;
}

const DEFAULT_CONFIG: ForwardLedgerConfig = {
  enabled: true,
  freezeModel: true, // Freeze weights by default for clean untouched OOS forward-testing
  startingBankroll: 1000,
  pollIntervalSec: 3,
  retrainIntervalHours: 6,
  minEvPct: DEFAULT_RISK_SETTINGS.minEvPct,
  kellyMultiplier: DEFAULT_RISK_SETTINGS.kellyMultiplier,
  maxStakePct: DEFAULT_RISK_SETTINGS.maxStakePct,
};

function clampNumber(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

function roundTo(val: number, decimals = 4): number {
  const f = 10 ** decimals;
  return Math.round(val * f) / f;
}

function computeVwapFromAsks(
  asks: ParsedBookLevel[],
  targetUsd: number,
  fallbackAsk: number
): { vwapAsk: number; levelsUsed: number; filledFully: boolean; totalAvailableUsd: number } {
  if (asks.length === 0) {
    return { vwapAsk: fallbackAsk, levelsUsed: 0, filledFully: false, totalAvailableUsd: 0 };
  }
  const desiredUsd = Math.max(1, targetUsd);
  let remainingUsd = desiredUsd;
  let totalShares = 0;
  let totalSpent = 0;
  let levelsUsed = 0;
  let totalAvailableUsd = 0;

  for (const lvl of asks) {
    const levelUsd = lvl.price * lvl.size;
    if (levelUsd <= 0) continue;
    totalAvailableUsd += levelUsd;
    if (remainingUsd > 1e-6) {
      levelsUsed++;
      const takeUsd = Math.min(remainingUsd, levelUsd);
      totalSpent += takeUsd;
      totalShares += takeUsd / lvl.price;
      remainingUsd -= takeUsd;
    }
  }

  // Never fabricate liquidity past the visible orderbook!
  const filledFully = remainingUsd <= 1e-4;
  const vwap = totalShares > 0 ? clampNumber(totalSpent / totalShares, 0.01, 0.99) : fallbackAsk;
  return {
    vwapAsk: roundTo(vwap, 4),
    levelsUsed,
    filledFully,
    totalAvailableUsd: roundTo(totalAvailableUsd, 2),
  };
}

function computeCleanL2MidpointRad(
  radBook: ForwardOrderbookSideSnapshot,
  direBook: ForwardOrderbookSideSnapshot,
  fallbackMidRad: number
): number {
  const mids: number[] = [];
  if (radBook.source === 'clob-l2' && radBook.bestBid !== null) {
    mids.push((radBook.bestBid + radBook.bestAsk) / 2);
  }
  if (direBook.source === 'clob-l2' && direBook.bestBid !== null) {
    mids.push(1 - (direBook.bestBid + direBook.bestAsk) / 2);
  }
  if (mids.length > 0) {
    const avg = mids.reduce((a, b) => a + b, 0) / mids.length;
    return roundTo(clampNumber(avg, 0.01, 0.99), 4);
  }
  return roundTo(clampNumber(fallbackMidRad, 0.01, 0.99), 4);
}

async function fetchClobOrderbookSide(
  tokenId: string | null,
  targetUsd: number,
  fallbackMid: number,
  gammaBestBid: number | null,
  gammaBestAsk: number | null
): Promise<{ snapshot: ForwardOrderbookSideSnapshot; rawAsks: ParsedBookLevel[] }> {
  const safeMid = clampNumber(fallbackMid, 0.01, 0.99);
  const defaultAsk = roundTo(
    gammaBestAsk !== null && gammaBestAsk > 0.005 && gammaBestAsk < 0.995
      ? gammaBestAsk
      : Math.min(0.99, safeMid + 0.01),
    4
  );
  const defaultBid =
    gammaBestBid !== null && gammaBestBid > 0.005 && gammaBestBid < 0.995
      ? roundTo(gammaBestBid, 4)
      : roundTo(Math.max(0.01, safeMid - 0.01), 4);
  const fallbackSource: ForwardOrderbookSideSnapshot['source'] =
    gammaBestAsk !== null && gammaBestAsk > 0.005 && gammaBestAsk < 0.995
      ? 'gamma-bbo'
      : 'mid-fallback';

  if (!tokenId || !TOKEN_ID_RE.test(tokenId)) {
    return {
      snapshot: {
        tokenId: null,
        bestBid: defaultBid,
        bestAsk: defaultAsk,
        topAskSizeUsd: null,
        askDepth1cUsd: null,
        vwapAsk: defaultAsk,
        levelsUsed: 0,
        source: fallbackSource,
      },
      rawAsks: [],
    };
  }

  try {
    const url = `${POLYMARKET_CLOB_URL}/book?token_id=${encodeURIComponent(tokenId)}`;
    const res = await fetch(url, {
      headers: {
        Accept: 'application/json',
        'User-Agent': 'AegisQuant-ForwardWorker/1.0',
      },
      signal: AbortSignal.timeout(6000),
    });
    if (!res.ok) {
      throw new Error(`CLOB HTTP ${res.status}`);
    }

    const body = (await res.json()) as {
      bids?: Array<{ price?: string | number; size?: string | number }>;
      asks?: Array<{ price?: string | number; size?: string | number }>;
      last_trade_price?: string | number | null;
      timestamp?: string | number | null;
    };

    const rawLastTrade =
      body.last_trade_price !== undefined && body.last_trade_price !== null && body.last_trade_price !== ''
        ? Number(body.last_trade_price)
        : NaN;
    const lastTradePrice =
      Number.isFinite(rawLastTrade) && rawLastTrade > 0.005 && rawLastTrade < 0.995
        ? roundTo(rawLastTrade, 4)
        : null;
    const rawBookTs =
      body.timestamp !== undefined && body.timestamp !== null && body.timestamp !== ''
        ? Number(body.timestamp)
        : NaN;
    const bookTimestamp = Number.isFinite(rawBookTs) && rawBookTs > 0 ? Math.round(rawBookTs) : null;

    const parsedAsks: ParsedBookLevel[] = (Array.isArray(body.asks) ? body.asks : [])
      .map((a) => ({ price: Number(a.price), size: Number(a.size) }))
      .filter((a) => Number.isFinite(a.price) && Number.isFinite(a.size) && a.price > 0.005 && a.price < 0.995 && a.size > 0)
      .sort((a, b) => a.price - b.price);

    const parsedBids: ParsedBookLevel[] = (Array.isArray(body.bids) ? body.bids : [])
      .map((b) => ({ price: Number(b.price), size: Number(b.size) }))
      .filter((b) => Number.isFinite(b.price) && Number.isFinite(b.size) && b.price > 0.005 && b.price < 0.995 && b.size > 0)
      .sort((a, b) => b.price - a.price);

    if (parsedAsks.length === 0) {
      return {
        snapshot: {
          tokenId,
          bestBid: parsedBids[0]?.price ? roundTo(parsedBids[0].price, 4) : defaultBid,
          bestAsk: defaultAsk,
          topAskSizeUsd: null,
          askDepth1cUsd: null,
          vwapAsk: defaultAsk,
          levelsUsed: 0,
          lastTradePrice,
          bookTimestamp,
          source: fallbackSource,
        },
        rawAsks: [],
      };
    }

    const bestAsk = roundTo(parsedAsks[0].price, 4);
    const bestBid = parsedBids[0] ? roundTo(parsedBids[0].price, 4) : defaultBid;
    const topAskSizeUsd = roundTo(parsedAsks[0].price * parsedAsks[0].size, 2);

    let depth1c = 0;
    for (const lvl of parsedAsks) {
      if (lvl.price <= bestAsk + 0.0101) {
        depth1c += lvl.price * lvl.size;
      } else {
        break;
      }
    }

    const { vwapAsk, levelsUsed, filledFully, totalAvailableUsd } = computeVwapFromAsks(
      parsedAsks,
      targetUsd,
      bestAsk
    );

    return {
      snapshot: {
        tokenId,
        bestBid,
        bestAsk,
        topAskSizeUsd,
        askDepth1cUsd: roundTo(depth1c, 2),
        totalAskDepthUsd: totalAvailableUsd,
        vwapAsk,
        levelsUsed,
        filledFully,
        lastTradePrice,
        bookTimestamp,
        source: 'clob-l2',
      },
      rawAsks: parsedAsks,
    };
  } catch {
    return {
      snapshot: {
        tokenId,
        bestBid: defaultBid,
        bestAsk: defaultAsk,
        topAskSizeUsd: null,
        askDepth1cUsd: null,
        totalAskDepthUsd: 0,
        vwapAsk: defaultAsk,
        levelsUsed: 0,
        filledFully: false,
        lastTradePrice: null,
        bookTimestamp: null,
        source: fallbackSource,
      },
      rawAsks: [],
    };
  }
}

function heroOverlapCount(a: number[], b: number[]): number {
  const setB = new Set(b.filter((h) => h > 0));
  let count = 0;
  for (const h of a) {
    if (h > 0 && setB.has(h)) count++;
  }
  return count;
}

function escapeCsvCell(val: unknown, isUntrustedText = false): string {
  if (val === null || val === undefined) return '';
  let str = String(val);
  if (isUntrustedText && /^[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export class ForwardLedgerWorker {
  private readonly dataDir: string;
  private readonly ledgerPath: string;
  private readonly pricePathLogger: PricePathLogger;
  private readonly deps: ForwardWorkerDeps;

  private config: ForwardLedgerConfig = { ...DEFAULT_CONFIG };
  private entries: ForwardLedgerEntry[] = [];

  private neuralNet = new DotaMatchNeuralNet();
  private kb: SeasonKnowledgeBase | null = null;
  private teams: ProTeam[] = [];
  private heroes: HeroStat[] = [];
  private modelState: ForwardModelState = {
    ready: false,
    training: false,
    trainedAt: null,
    trainingMatchCount: 0,
    patchName: 'Pending',
    oofAcc: 0,
    oofLogLoss: 0,
    oofRocAuc: 0,
    learnedBeta: DEFAULT_RISK_SETTINGS.draftResidualBeta,
    modelVersionTag: 'uninitialized',
    lastError: null,
  };

  private runtime: ForwardWorkerRuntime;

  private scanTimer: NodeJS.Timeout | null = null;
  private settleTimer: NodeJS.Timeout | null = null;
  private retrainTimer: NodeJS.Timeout | null = null;
  private running = false;
  private readonly idlePollIntervalSec = 15;
  private currentPollIntervalSec = 15;
  private scanPromise: Promise<{ capturedNow: number; activePolyDrafts: number }> | null = null;
  private settlePromise: Promise<{ settledNow: number; voidedNow: number }> | null = null;
  private trainInFlight = false;
  private loadedFromDisk = false;
  private staticDraftCache = new Map<
    string,
    {
      liveFeat: ReturnType<typeof buildLiveMatchFeatures>;
      explained: ReturnType<DotaMatchNeuralNet['explainPrediction']>;
    }
  >();

  constructor(deps: ForwardWorkerDeps) {
    this.deps = deps;
    this.dataDir = path.resolve(process.cwd(), 'data');
    this.ledgerPath = path.resolve(this.dataDir, 'forward-ledger.json');
    this.pricePathLogger = new PricePathLogger(this.dataDir);
    this.runtime = {
      startedAt: Date.now(),
      lastScanAt: null,
      lastSettleAt: null,
      scansCompleted: 0,
      activeLiveCount: 0,
      activePolymarketDraftCount: 0,
      lastScanNote: 'Initializing 24/7 Pick-10 monitor...',
      ledgerFilePath: './data/forward-ledger.json',
      draftPollIntervalSec: DEFAULT_CONFIG.pollIntervalSec,
      idlePollIntervalSec: this.idlePollIntervalSec,
      currentPollIntervalSec: this.idlePollIntervalSec,
      pricePathCount: 0,
      pricePathFilePath: this.pricePathLogger.getDisplayPath(),
    };
  }

  private assertSafeLedgerPath(): void {
    if (!this.ledgerPath.startsWith(this.dataDir + path.sep)) {
      throw new Error('Invalid ledger storage path boundary.');
    }
  }

  private async loadFromDisk(): Promise<void> {
    if (this.loadedFromDisk) return;
    this.assertSafeLedgerPath();
    try {
      const raw = await fs.readFile(this.ledgerPath, 'utf8');
      const parsed = JSON.parse(raw) as Partial<PersistedForwardLedger>;
      if (parsed && typeof parsed === 'object') {
        if (parsed.config && typeof parsed.config === 'object') {
          this.config = {
            ...DEFAULT_CONFIG,
            enabled: typeof parsed.config.enabled === 'boolean' ? parsed.config.enabled : DEFAULT_CONFIG.enabled,
            freezeModel:
              typeof parsed.config.freezeModel === 'boolean'
                ? parsed.config.freezeModel
                : DEFAULT_CONFIG.freezeModel,
            startingBankroll:
              typeof parsed.config.startingBankroll === 'number' && Number.isFinite(parsed.config.startingBankroll)
                ? clampNumber(parsed.config.startingBankroll, 10, 1_000_000)
                : DEFAULT_CONFIG.startingBankroll,
            pollIntervalSec:
              typeof parsed.config.pollIntervalSec === 'number' && Number.isFinite(parsed.config.pollIntervalSec)
                ? parsed.config.pollIntervalSec === 15
                  ? DEFAULT_CONFIG.pollIntervalSec
                  : clampNumber(Math.round(parsed.config.pollIntervalSec), 2, 120)
                : DEFAULT_CONFIG.pollIntervalSec,
            retrainIntervalHours:
              typeof parsed.config.retrainIntervalHours === 'number' &&
              Number.isFinite(parsed.config.retrainIntervalHours)
                ? clampNumber(Math.round(parsed.config.retrainIntervalHours), 1, 72)
                : DEFAULT_CONFIG.retrainIntervalHours,
            minEvPct:
              typeof parsed.config.minEvPct === 'number' && Number.isFinite(parsed.config.minEvPct)
                ? clampNumber(parsed.config.minEvPct, 0, 25)
                : DEFAULT_CONFIG.minEvPct,
            kellyMultiplier:
              typeof parsed.config.kellyMultiplier === 'number' && Number.isFinite(parsed.config.kellyMultiplier)
                ? clampNumber(parsed.config.kellyMultiplier, 0.05, 0.5)
                : DEFAULT_CONFIG.kellyMultiplier,
            maxStakePct:
              typeof parsed.config.maxStakePct === 'number' && Number.isFinite(parsed.config.maxStakePct)
                ? clampNumber(parsed.config.maxStakePct, 1, 20)
                : DEFAULT_CONFIG.maxStakePct,
          };
        }
        if (Array.isArray(parsed.entries)) {
          this.entries = parsed.entries;
        }
      }
      this.recomputeBankrollLedger();
      this.refreshLearnedBeta();
    } catch (err) {
      const code = (err as NodeJS.ErrnoException)?.code;
      if (code !== 'ENOENT') {
        console.error('[ForwardWorker] Failed to read forward-ledger.json:', err instanceof Error ? err.message : err);
      }
    } finally {
      this.loadedFromDisk = true;
      await this.pricePathLogger.initCount();
      this.runtime.pricePathCount = this.pricePathLogger.getSnapshotCount();
    }
  }

  private async saveToDisk(): Promise<void> {
    this.assertSafeLedgerPath();
    await fs.mkdir(this.dataDir, { recursive: true });
    const tmpPath = path.resolve(this.dataDir, `forward-ledger.${process.pid}.${Date.now()}.tmp`);
    if (!tmpPath.startsWith(this.dataDir + path.sep)) {
      throw new Error('Invalid temporary storage path boundary.');
    }
    const payload: PersistedForwardLedger = {
      version: 1,
      config: this.config,
      entries: this.entries,
    };
    await fs.writeFile(tmpPath, JSON.stringify(payload, null, 2), 'utf8');
    await fs.rename(tmpPath, this.ledgerPath);
  }

  private refreshLearnedBeta(): void {
    const settledObs = this.entries
      .filter((e) => e.status === 'settled' && e.actualRadiantWin !== null)
      .map((e) => ({
        marketMidRad: e.l2MidRad ?? e.marketMidRad,
        draftResidualLogit: e.draftResidualLogit,
        radiantWin: e.actualRadiantWin ? 1 : 0,
      }));
    this.modelState.learnedBeta = fitWalkForwardDraftBeta(settledObs, 0.35, 5.0);
  }

  private recomputeBankrollLedger(): void {
    const sorted = [...this.entries].sort((a, b) => a.capturedAt - b.capturedAt);
    let bankroll = this.config.startingBankroll;

    for (const entry of sorted) {
      entry.bankrollBefore = roundTo(bankroll, 2);
      const chosenBook = entry.pickSide === 'Dire' ? entry.direBook : entry.radiantBook;
      const capUsd =
        chosenBook && typeof chosenBook.totalAskDepthUsd === 'number' && chosenBook.totalAskDepthUsd > 0
          ? chosenBook.totalAskDepthUsd
          : Infinity;
      const feeRate =
        typeof entry.takerFeeRate === 'number' && Number.isFinite(entry.takerFeeRate)
          ? entry.takerFeeRate
          : DEFAULT_RISK_SETTINGS.takerFeeRate ?? 0.05;
      const feeExp =
        typeof entry.feeExponent === 'number' && Number.isFinite(entry.feeExponent)
          ? entry.feeExponent
          : DEFAULT_RISK_SETTINGS.feeExponent ?? 1;

      if (entry.pickSide !== 'Pass' && entry.kellyPct > 0 && entry.fillPrice !== null && entry.fillPrice > 0.01) {
        const rawStake = Math.min(bankroll, Math.max(0, (bankroll * entry.kellyPct) / 100));
        const stake = roundTo(Math.min(rawStake, capUsd), 2);
        entry.intendedStakeUsd = stake;
        const effectiveCost = computePolymarketEffectiveCost(entry.fillPrice, feeRate, feeExp, 0);
        entry.feeUsd = roundTo(stake * (1 - entry.fillPrice / effectiveCost), 2);

        if (entry.status === 'settled' && entry.actualRadiantWin !== null) {
          const won =
            entry.pickSide === 'Radiant' ? entry.actualRadiantWin : !entry.actualRadiantWin;
          entry.won = won;
          // Exact net payout after Polymarket parabolic taker fee (fee = shares * rate * p * (1-p))
          const pnl = won ? stake * (1 / effectiveCost - 1) : -stake;
          entry.pnlUsd = roundTo(pnl, 2);
          bankroll = Math.max(0, bankroll + entry.pnlUsd);
        } else {
          entry.won = null;
          entry.pnlUsd = 0;
        }
      } else {
        entry.intendedStakeUsd = 0;
        entry.feeUsd = 0;
        entry.won = null;
        entry.pnlUsd = 0;
      }
      entry.bankrollAfter = roundTo(bankroll, 2);
      // Settle frozen shadow variants (S1..S4 & partial S2) alongside real bets without ever touching bankrollAfter
      settleShadowBetsOnEntry(entry);
    }

    this.entries = sorted;
  }

  private scheduleNextScan(delaySec?: number): void {
    if (!this.running) return;
    if (this.scanTimer) {
      clearTimeout(this.scanTimer);
      this.scanTimer = null;
    }
    const sec = delaySec ?? this.currentPollIntervalSec;
    this.runtime.currentPollIntervalSec = sec;
    this.runtime.draftPollIntervalSec = clampNumber(this.config.pollIntervalSec, 2, 10);
    this.runtime.idlePollIntervalSec = this.idlePollIntervalSec;
    this.scanTimer = setTimeout(() => {
      this.scanTimer = null;
      const run = async () => {
        if (this.config.enabled && this.modelState.ready) {
          await this.scanLiveDraftsOnce();
        }
      };
      void run().finally(() => {
        this.scheduleNextScan();
      });
    }, sec * 1000);
    this.scanTimer.unref?.();
  }

  public async start(): Promise<void> {
    await this.loadFromDisk();
    this.running = true;

    // Non-blocking boot: train frozen model 2s after HTTP listen so startup is instant
    setTimeout(() => {
      void this.retrainModel(false, false).then(() => {
        if (this.config.enabled) {
          void this.scanLiveDraftsOnce().finally(() => {
            this.scheduleNextScan();
          });
        } else {
          this.scheduleNextScan();
        }
        void this.settlePendingEntriesOnce();
      });
    }, 2000);

    // 4-minute auto-settler for pending forward-test entries (settles both real and shadow columns)
    this.settleTimer = setInterval(() => {
      void this.settlePendingEntriesOnce();
    }, 4 * 60 * 1000);
    this.settleTimer.unref?.();

    // Periodic model refresh check every 30 minutes (respects freezeModel and retrainIntervalHours)
    this.retrainTimer = setInterval(() => {
      if (this.config.freezeModel) return;
      const last = this.modelState.trainedAt ?? 0;
      const elapsedMs = Date.now() - last;
      if (elapsedMs >= this.config.retrainIntervalHours * 3600 * 1000) {
        void this.retrainModel(false, true);
      }
    }, 30 * 60 * 1000);
    this.retrainTimer.unref?.();
  }

  public stop(): void {
    this.running = false;
    if (this.scanTimer) clearTimeout(this.scanTimer);
    if (this.settleTimer) clearInterval(this.settleTimer);
    if (this.retrainTimer) clearInterval(this.retrainTimer);
    this.scanTimer = null;
    this.settleTimer = null;
    this.retrainTimer = null;
  }

  public async retrainModel(force = false, refreshOpenDota = false): Promise<ForwardModelState> {
    await this.loadFromDisk();
    if (this.trainInFlight) return this.modelState;
    if (this.config.freezeModel && this.modelState.ready && !force) {
      return this.modelState;
    }

    this.trainInFlight = true;
    this.modelState.training = true;
    this.modelState.lastError = null;

    try {
      const { heroes, teams, matches } = await this.deps.fetchBootstrapCore(1000, refreshOpenDota);
      if (matches.length < 40) {
        throw new Error(`Insufficient OpenDota matches (${matches.length}) for headless model.`);
      }
      const { samples, kb } = buildTrainingDatasetAndKnowledgeBase(matches, heroes, teams);
      const net = new DotaMatchNeuralNet();
      const summary = await net.trainAsync(samples, DEFAULT_HYPERPARAMS);

      this.neuralNet = net;
      this.kb = kb;
      this.teams = teams;
      this.heroes = heroes;
      this.refreshLearnedBeta();

      const trainedAt = Date.now();
      const patchSlug = (kb.latestPatchName || 'latest').replace(/[^0-9a-zA-Z.]/g, '');
      const dateStamp = new Date(trainedAt).toISOString().slice(0, 10);

      this.modelState = {
        ready: true,
        training: false,
        trainedAt,
        trainingMatchCount: matches.length,
        patchName: kb.latestPatchName || 'Latest',
        oofAcc: roundTo(summary.finalValAcc, 4),
        oofLogLoss: roundTo(summary.finalValLoss, 4),
        oofRocAuc: roundTo(summary.rocAuc, 4),
        learnedBeta: this.modelState.learnedBeta,
        modelVersionTag: `p${patchSlug}-n${matches.length}-${dateStamp}`,
        lastError: null,
      };
      this.runtime.lastScanNote = `Model ready (${this.modelState.modelVersionTag}) · adaptive ${clampNumber(this.config.pollIntervalSec, 2, 10)}s draft / ${this.idlePollIntervalSec}s idle poll`;
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Headless model training failed';
      this.modelState.lastError = msg;
      this.modelState.training = false;
      this.runtime.lastScanNote = `Model init error: ${msg}`;
      console.error('[ForwardWorker] Model training error:', msg);
    } finally {
      this.trainInFlight = false;
      this.modelState.training = false;
    }

    return this.modelState;
  }

  private findDuplicateEntry(
    liveMatch: LiveOpenDotaMatch,
    radHeroes: number[],
    direHeroes: number[],
    nowMs: number
  ): ForwardLedgerEntry | null {
    const isNumericId = /^\d{6,}$/.test(liveMatch.match_id);
    const recentWindowMs = 3.5 * 60 * 60 * 1000;

    for (const existing of this.entries) {
      if (isNumericId && existing.matchId === liveMatch.match_id) {
        return existing;
      }
      if (Math.abs(nowMs - existing.capturedAt) > recentWindowMs) continue;

      const sameTeamsDirect =
        teamNamesMatch(existing.radiantName, liveMatch.radiant_name) &&
        teamNamesMatch(existing.direName, liveMatch.dire_name);
      const sameTeamsSwapped =
        teamNamesMatch(existing.radiantName, liveMatch.dire_name) &&
        teamNamesMatch(existing.direName, liveMatch.radiant_name);
      if (!sameTeamsDirect && !sameTeamsSwapped) continue;

      const mapMatches =
        liveMatch.map_number &&
        existing.mapNumber &&
        liveMatch.map_number === existing.mapNumber;

      const overlapDirect =
        heroOverlapCount(existing.radiantHeroes, radHeroes) +
        heroOverlapCount(existing.direHeroes, direHeroes);
      const overlapSwapped =
        heroOverlapCount(existing.radiantHeroes, direHeroes) +
        heroOverlapCount(existing.direHeroes, radHeroes);

      if (mapMatches || Math.max(overlapDirect, overlapSwapped) >= 7) {
        return existing;
      }
    }

    return null;
  }

  public async scanLiveDraftsOnce(): Promise<{ capturedNow: number; activePolyDrafts: number }> {
    if (this.scanPromise) return this.scanPromise;
    this.scanPromise = this.runScanLiveDraftsInternal().finally(() => {
      this.scanPromise = null;
    });
    return this.scanPromise;
  }

  private async runScanLiveDraftsInternal(): Promise<{ capturedNow: number; activePolyDrafts: number }> {
    await this.loadFromDisk();

    if (!this.modelState.ready || !this.kb) {
      if (!this.trainInFlight) {
        void this.retrainModel(false, false);
      }
      this.runtime.lastScanNote = 'Waiting for headless stacked ensemble to finish training...';
      return { capturedNow: 0, activePolyDrafts: 0 };
    }

    const nowMs = Date.now();
    let capturedNow = 0;

    try {
      // Fetch Polymarket active map events first so Hawk.live only fast-polls detail pages
      // for Polymarket-matched series in draft or within 5 minutes after Pick 10.
      const polyEvents = await this.deps.fetchPolymarketEvents(true);
      const isPriorityPolymarketSeries = (team1Name: string, team2Name: string): boolean => {
        if (!team1Name || !team2Name) return false;
        const m = findMatchingPolymarketEvent(team1Name, team2Name, polyEvents, 'map');
        return Boolean(m && m.market.marketType === 'map');
      };
      const liveMatches = await this.deps.fetchLiveMatches(true, isPriorityPolymarketSeries);

      this.runtime.activeLiveCount = liveMatches.length;
      this.runtime.lastScanAt = nowMs;
      this.runtime.scansCompleted += 1;

      const matchedDrafts: Array<{
        live: LiveOpenDotaMatch;
        matched: NonNullable<ReturnType<typeof findMatchingPolymarketEvent>>;
      }> = [];

      for (const live of liveMatches) {
        const matched = findMatchingPolymarketEvent(
          live.radiant_name,
          live.dire_name,
          polyEvents,
          'map',
          live.map_number
        );
        if (matched && matched.market.marketType === 'map') {
          matchedDrafts.push({ live, matched });
        }
      }

      this.runtime.activePolymarketDraftCount = matchedDrafts.length;

      let skippedIncomplete = 0;
      let skippedInProgress = 0;
      let alreadyCaptured = 0;

      // Prune completed or stale price-path trackers
      this.pricePathLogger.pruneStaleTrackers(nowMs);

      const buildPricePathSnapshot = (params: {
        tsMs: number;
        matchKey: string;
        mapNumber: number | null;
        radiantName: string;
        direName: string;
        radiantSideConfirmed: boolean;
        marketId: string;
        stage: PricePathSnapshot['snapshot_stage'];
        postPick10Sec: number | null;
        radHeroes: number[];
        direHeroes: number[];
        hawkDraftClock: number | null;
        banCount: number | null;
        radBook: ForwardOrderbookSideSnapshot;
        direBook: ForwardOrderbookSideSnapshot;
        midRad: number;
        residualLogitAtPick10: number | null;
      }): PricePathSnapshot => {
        const lastTradePrice =
          params.radBook.lastTradePrice !== null && params.radBook.lastTradePrice !== undefined
            ? params.radBook.lastTradePrice
            : params.direBook.lastTradePrice !== null && params.direBook.lastTradePrice !== undefined
            ? roundTo(1 - params.direBook.lastTradePrice, 4)
            : null;
        const lastTradeTs =
          params.radBook.lastTradePrice !== null && params.radBook.lastTradePrice !== undefined
            ? params.radBook.bookTimestamp ?? null
            : params.direBook.lastTradePrice !== null && params.direBook.lastTradePrice !== undefined
            ? params.direBook.bookTimestamp ?? null
            : null;

        return {
          ts_iso: new Date(params.tsMs).toISOString(),
          match_key: params.matchKey,
          map_number: params.mapNumber,
          radiant_name: params.radiantName,
          dire_name: params.direName,
          team_for_mid: params.radiantName,
          radiant_side_confirmed: params.radiantSideConfirmed,
          polymarket_market_id: params.marketId,
          snapshot_stage: params.stage,
          post_pick10_sec: params.postPick10Sec,
          picked_count: params.radHeroes.length + params.direHeroes.length,
          ban_count: params.banCount,
          rad_heroes: params.radHeroes.slice(0, 5),
          dire_heroes: params.direHeroes.slice(0, 5),
          hawk_draft_clock: params.hawkDraftClock,
          pm_seen_at: null,
          rad_bid: params.radBook.bestBid,
          rad_ask: params.radBook.bestAsk,
          dire_bid: params.direBook.bestBid,
          dire_ask: params.direBook.bestAsk,
          mid_rad: roundTo(params.midRad, 4),
          rad_depth_1c_usd: params.radBook.askDepth1cUsd,
          dire_depth_1c_usd: params.direBook.askDepth1cUsd,
          last_trade_price: lastTradePrice,
          last_trade_ts: lastTradeTs,
          residual_logit_at_pick10: params.residualLogitAtPick10,
        };
      };

      let anyMatchedInDraft = false;

      for (const { live, matched } of matchedDrafts) {
        const radPlayers = live.players.filter((p) => p.team === 0);
        const direPlayers = live.players.filter((p) => p.team === 1);
        const radHeroes = radPlayers.map((p) => p.hero_id).filter((h) => h > 0);
        const direHeroes = direPlayers.map((p) => p.hero_id).filter((h) => h > 0);
        const pickedCount = radHeroes.length + direHeroes.length;
        // Key trackers by stable polymarket_market_id so pre-draft synthetic hawk-s<series>-g<map>
        // seamlessly aligns and re-keys once Hawk.live creates the real hawk-<id> map!
        const trajKey = matched.market.id;

        const { event, market, swapped } = matched;
        const mMidRad = clampNumber(swapped ? market.prices[1] : market.prices[0], 0.01, 0.99);
        const mMidDire = clampNumber(swapped ? market.prices[0] : market.prices[1], 0.01, 0.99);
        const rTok = market.clobTokenIds ? (swapped ? market.clobTokenIds[1] : market.clobTokenIds[0]) : null;
        const dTok = market.clobTokenIds ? (swapped ? market.clobTokenIds[0] : market.clobTokenIds[1]) : null;
        const rGBid = !swapped ? market.bestBid : market.bestAsk !== null ? roundTo(1 - market.bestAsk, 4) : null;
        const rGAsk = !swapped ? market.bestAsk : market.bestBid !== null ? roundTo(1 - market.bestBid, 4) : null;
        const dGBid = swapped ? market.bestBid : market.bestAsk !== null ? roundTo(1 - market.bestAsk, 4) : null;
        const dGAsk = swapped ? market.bestAsk : market.bestBid !== null ? roundTo(1 - market.bestBid, 4) : null;
        const hawkDraftClock =
          typeof live.hawk_draft_clock === 'number' && Number.isFinite(live.hawk_draft_clock)
            ? live.hawk_draft_clock
            : live.game_time > 0
            ? live.game_time
            : null;
        const banCount =
          typeof live.ban_count === 'number' && Number.isFinite(live.ban_count)
            ? live.ban_count
            : null;
        const radiantSideConfirmed =
          live.radiant_side_confirmed !== undefined
            ? live.radiant_side_confirmed
            : !live.match_id.startsWith('hawk-s');

        let tracker: PricePathMapTracker | undefined = this.pricePathLogger.trackers.get(trajKey);
        if (!tracker) {
          tracker = {
            key: trajKey,
            matchKey: live.match_id,
            marketId: market.id,
            mapNumber: live.map_number ?? null,
            radiantName: live.radiant_name,
            direName: live.dire_name,
            radiantSideConfirmed,
            radTokenId: rTok,
            direTokenId: dTok,
            fallbackMidRad: mMidRad,
            radGammaBid: rGBid,
            radGammaAsk: rGAsk,
            direGammaBid: dGBid,
            direGammaAsk: dGAsk,
            updatedAt: nowMs,
            preDraftLogged: false,
            lastPickedCount: 0,
            lastRadHeroes: radHeroes.slice(0, 5),
            lastDireHeroes: direHeroes.slice(0, 5),
            lastHawkDraftClock: hawkDraftClock,
            lastBanCount: banCount,
            pick10AtMs: null,
            residualLogitAtPick10: null,
            firedPostOffsets: new Set<number>(),
            milestones: {},
            partialS2: { pick8: null, pick9: null },
          };
          this.pricePathLogger.trackers.set(trajKey, tracker);
        } else {
          // If an earlier pre-draft snapshot used synthetic hawk-s<series>-g<map> (or unconfirmed Radiant),
          // re-key the tracker & rewrite earlier price-path rows (flipping mid_rad/bid/ask if Radiant swapped).
          const transitionedToConfirmedMap =
            radiantSideConfirmed &&
            (!tracker.radiantSideConfirmed ||
              (tracker.matchKey.startsWith('hawk-s') && tracker.matchKey !== live.match_id));
          if (transitionedToConfirmedMap) {
            const flippedSides =
              teamNamesMatch(tracker.radiantName, live.dire_name) &&
              teamNamesMatch(tracker.direName, live.radiant_name);
            if (flippedSides) {
              for (const k of [7, 8, 9] as const) {
                const m = tracker.milestones[k];
                if (m) {
                  tracker.milestones[k] = { midRad: roundTo(1 - m.midRad, 4), at: m.at };
                }
              }
            }
            const oldMatchKey = tracker.matchKey;
            tracker.matchKey = live.match_id;
            tracker.radiantName = live.radiant_name;
            tracker.direName = live.dire_name;
            tracker.radiantSideConfirmed = true;
            await this.pricePathLogger.realignPreDraftRows({
              marketId: market.id,
              oldMatchKey,
              newMatchKey: live.match_id,
              confirmedRadiantName: live.radiant_name,
              confirmedDireName: live.dire_name,
              flippedSides,
            });
          } else if (radiantSideConfirmed && !tracker.matchKey.startsWith('hawk-s')) {
            tracker.matchKey = live.match_id;
            tracker.radiantName = live.radiant_name;
            tracker.direName = live.dire_name;
            tracker.radiantSideConfirmed = true;
          }

          tracker.updatedAt = nowMs;
          tracker.radTokenId = rTok ?? tracker.radTokenId;
          tracker.direTokenId = dTok ?? tracker.direTokenId;
          tracker.fallbackMidRad = mMidRad;
          tracker.radGammaBid = rGBid;
          tracker.radGammaAsk = rGAsk;
          tracker.direGammaBid = dGBid;
          tracker.direGammaAsk = dGAsk;
          tracker.lastRadHeroes = radHeroes.slice(0, 5);
          tracker.lastDireHeroes = direHeroes.slice(0, 5);
          tracker.lastHawkDraftClock = hawkDraftClock;
          tracker.lastBanCount = banCount;
        }

        if (pickedCount < 10) {
          anyMatchedInDraft = true;
        }

        // Part A: Price-path logging BEFORE skippedIncomplete continue
        // 1) Pre-draft baseline once when picked_count === 0
        // 2) Every time picked_count increases during picks 1..9
        if (pickedCount < 10 && live.game_time <= 120) {
          const shouldLogPreDraft = pickedCount === 0 && !tracker.preDraftLogged;
          const shouldLogPickChange = pickedCount >= 1 && pickedCount > tracker.lastPickedCount;

          if ((shouldLogPreDraft || shouldLogPickChange) && mMidRad > 0.04 && mMidRad < 0.96) {
            const [rBookM, dBookM] = await Promise.all([
              fetchClobOrderbookSide(rTok, 50, mMidRad, rGBid, rGAsk),
              fetchClobOrderbookSide(dTok, 50, mMidDire, dGBid, dGAsk),
            ]);
            const cleanMid = computeCleanL2MidpointRad(rBookM.snapshot, dBookM.snapshot, mMidRad);

            await this.pricePathLogger.appendSnapshot(
              buildPricePathSnapshot({
                tsMs: nowMs,
                matchKey: tracker.matchKey,
                mapNumber: live.map_number ?? null,
                radiantName: live.radiant_name,
                direName: live.dire_name,
                radiantSideConfirmed,
                marketId: market.id,
                stage: shouldLogPreDraft ? 'pre_draft' : 'pick',
                postPick10Sec: null,
                radHeroes,
                direHeroes,
                hawkDraftClock,
                banCount,
                radBook: rBookM.snapshot,
                direBook: dBookM.snapshot,
                midRad: cleanMid,
                residualLogitAtPick10: null,
              })
            );

            if (shouldLogPreDraft) {
              tracker.preDraftLogged = true;
            } else {
              tracker.lastPickedCount = pickedCount;
            }

            // Record Pick 7 / 8 / 9 midpoint milestones for ledger summary
            if (pickedCount === 7 || pickedCount === 8 || pickedCount === 9) {
              tracker.milestones[pickedCount] = { midRad: cleanMid, at: nowMs };
            }

            // Optional Part B enhancement: run frozen S2 at Pick 8 and Pick 9 using partial hero sets
            if (pickedCount === 8 || pickedCount === 9) {
              try {
                const resolvedRadIdPartial =
                  live.radiant_team_id || matchProTeamByName(live.radiant_name, this.teams)?.team_id || null;
                const resolvedDireIdPartial =
                  live.dire_team_id || matchProTeamByName(live.dire_name, this.teams)?.team_id || null;
                const rSlotsP: PlayerSlotAssignment[] = radPlayers.slice(0, 5).map((p, i) => ({
                  accountId: p.account_id,
                  playerName: p.name || `Radiant ${i + 1}`,
                  heroId: p.hero_id > 0 ? p.hero_id : null,
                }));
                const dSlotsP: PlayerSlotAssignment[] = direPlayers.slice(0, 5).map((p, i) => ({
                  accountId: p.account_id,
                  playerName: p.name || `Dire ${i + 1}`,
                  heroId: p.hero_id > 0 ? p.hero_id : null,
                }));
                const partialFeat = buildLiveMatchFeatures(
                  {
                    radiantTeamId: resolvedRadIdPartial,
                    direTeamId: resolvedDireIdPartial,
                    radiantProfile: null,
                    direProfile: null,
                    headToHead: null,
                    radiantSlots: rSlotsP,
                    direSlots: dSlotsP,
                    livePlayerPerf: {},
                    liveHeroMatchups: {},
                  },
                  this.kb
                );
                const partialPred = this.neuralNet.predictDetail(partialFeat.featureVector);
                if (Number.isFinite(partialPred.draftResidualLogit)) {
                  const pFeeRate =
                    typeof market.takerFeeRate === 'number' && Number.isFinite(market.takerFeeRate)
                      ? market.takerFeeRate
                      : DEFAULT_RISK_SETTINGS.takerFeeRate ?? 0.05;
                  const pFeeExp =
                    typeof market.feeExponent === 'number' && Number.isFinite(market.feeExponent)
                      ? market.feeExponent
                      : DEFAULT_RISK_SETTINGS.feeExponent ?? 1;
                  const partialShadowRes = evaluatePartialShadowS2({
                    l2MidRad: cleanMid,
                    draftResidualLogit: partialPred.draftResidualLogit,
                    liveBeta: this.modelState.learnedBeta,
                    radBook: rBookM.snapshot,
                    direBook: dBookM.snapshot,
                    radRawAsks: rBookM.rawAsks,
                    direRawAsks: dBookM.rawAsks,
                    takerFeeRate: pFeeRate,
                    feeExponent: pFeeExp,
                  });
                  if (pickedCount === 8) tracker.partialS2.pick8 = partialShadowRes;
                  else tracker.partialS2.pick9 = partialShadowRes;
                }
              } catch {
                // Partial hero scoring failed safely — leave null
              }
            }
          }

          skippedIncomplete++;
          continue;
        }

        if (radHeroes.length < 5 || direHeroes.length < 5) {
          skippedIncomplete++;
          continue;
        }

        // Only capture right after Pick 10 locks (pre-horn or before the 2-minute mark)
        // Never capture mid-game live odds after first blood / laning phase shifts prices
        if (live.game_time > 120) {
          skippedInProgress++;
          continue;
        }

        const dup = this.findDuplicateEntry(live, radHeroes, direHeroes, nowMs);
        if (dup) {
          alreadyCaptured++;
          continue;
        }

        const marketMidRad = clampNumber(swapped ? market.prices[1] : market.prices[0], 0.01, 0.99);
        const marketMidDire = clampNumber(swapped ? market.prices[0] : market.prices[1], 0.01, 0.99);

        // Guard against already-resolved or garbage market prices
        if (marketMidRad <= 0.04 || marketMidRad >= 0.96) {
          continue;
        }

        const radTokenId = market.clobTokenIds ? (swapped ? market.clobTokenIds[1] : market.clobTokenIds[0]) : null;
        const direTokenId = market.clobTokenIds ? (swapped ? market.clobTokenIds[0] : market.clobTokenIds[1]) : null;

        // Gamma bestBid/bestAsk correspond to outcome[0]
        const radGammaBid = !swapped ? market.bestBid : market.bestAsk !== null ? roundTo(1 - market.bestAsk, 4) : null;
        const radGammaAsk = !swapped ? market.bestAsk : market.bestBid !== null ? roundTo(1 - market.bestBid, 4) : null;
        const direGammaBid = swapped ? market.bestBid : market.bestAsk !== null ? roundTo(1 - market.bestAsk, 4) : null;
        const direGammaAsk = swapped ? market.bestAsk : market.bestBid !== null ? roundTo(1 - market.bestBid, 4) : null;

        // Pass 1: Read real Polymarket CLOB L2 orderbook on both sides
        const [radBookRes, direBookRes] = await Promise.all([
          fetchClobOrderbookSide(radTokenId, 50, marketMidRad, radGammaBid, radGammaAsk),
          fetchClobOrderbookSide(direTokenId, 50, marketMidDire, direGammaBid, direGammaAsk),
        ]);

        // Resolve OpenDota team IDs cleanly for Glicko / side-affinity features
        const resolvedRadTeamId =
          live.radiant_team_id || matchProTeamByName(live.radiant_name, this.teams)?.team_id || null;
        const resolvedDireTeamId =
          live.dire_team_id || matchProTeamByName(live.dire_name, this.teams)?.team_id || null;

        const radSlots: PlayerSlotAssignment[] = radPlayers.slice(0, 5).map((p, i) => ({
          accountId: p.account_id,
          playerName: p.name || `Radiant ${i + 1}`,
          heroId: p.hero_id > 0 ? p.hero_id : null,
        }));
        const direSlots: PlayerSlotAssignment[] = direPlayers.slice(0, 5).map((p, i) => ({
          accountId: p.account_id,
          playerName: p.name || `Dire ${i + 1}`,
          heroId: p.hero_id > 0 ? p.hero_id : null,
        }));

        const liveFeat = buildLiveMatchFeatures(
          {
            radiantTeamId: resolvedRadTeamId,
            direTeamId: resolvedDireTeamId,
            radiantProfile: null,
            direProfile: null,
            headToHead: null,
            radiantSlots: radSlots,
            direSlots: direSlots,
            livePlayerPerf: {},
            liveHeroMatchups: {},
          },
          this.kb
        );

        const predDetail = this.neuralNet.predictDetail(liveFeat.featureVector);

        const takerFeeRate =
          typeof market.takerFeeRate === 'number' && Number.isFinite(market.takerFeeRate)
            ? market.takerFeeRate
            : DEFAULT_RISK_SETTINGS.takerFeeRate ?? 0.05;
        const feeExponent =
          typeof market.feeExponent === 'number' && Number.isFinite(market.feeExponent)
            ? market.feeExponent
            : DEFAULT_RISK_SETTINGS.feeExponent ?? 1;

        const riskSettings: BettingRiskSettings = {
          ...DEFAULT_RISK_SETTINGS,
          draftResidualBeta: this.modelState.learnedBeta,
          minEvPct: this.config.minEvPct,
          kellyMultiplier: this.config.kellyMultiplier,
          maxStakePct: this.config.maxStakePct,
          takerFeePct: 0,
          takerFeeRate,
          feeExponent,
        };

        // Clean L2 orderbook midpoint anchor — strictly separated from VWAP execution fill price!
        const l2MidRad = computeCleanL2MidpointRad(
          radBookRes.snapshot,
          direBookRes.snapshot,
          marketMidRad
        );
        const l2MidDire = roundTo(1 - l2MidRad, 4);

        // Pass 1 evaluation: anchor on clean L2 mid, charge top-of-book ask + exact Polymarket taker fee
        const evalPass1 = evaluatePolymarketOdds(
          predDetail.radiantProb,
          radBookRes.snapshot.bestAsk,
          direBookRes.snapshot.bestAsk,
          'map',
          riskSettings,
          predDetail.draftResidualLogit,
          predDetail.ensembleStd,
          liveFeat.ratingUncertainty,
          l2MidRad
        );

        const currentBankroll = this.getCurrentBankroll();
        let finalEval = evalPass1;
        let finalRadBook = radBookRes.snapshot;
        let finalDireBook = direBookRes.snapshot;
        let executionBlockReason: string | null = null;

        // Pass 2: If a trade triggers, verify live L2 book exists and walk visible depth without fabricating fills
        if (evalPass1.recommendation !== 'No Edge (Pass)') {
          const isRadPick = evalPass1.recommendation === 'Buy Radiant';
          const initialKellyPct = isRadPick
            ? evalPass1.radiant.quarterKellyPct
            : evalPass1.dire.quarterKellyPct;
          const clipUsd = Math.max(5, (currentBankroll * initialKellyPct) / 100);
          const sideBookRes = isRadPick ? radBookRes : direBookRes;

          if (sideBookRes.snapshot.source !== 'clob-l2' || sideBookRes.rawAsks.length === 0) {
            executionBlockReason = 'No live CLOB L2 book (no fill)';
          } else {
            const walked = computeVwapFromAsks(
              sideBookRes.rawAsks,
              clipUsd,
              sideBookRes.snapshot.bestAsk
            );
            if (walked.totalAvailableUsd < 5) {
              executionBlockReason = `Thin L2 book ($${walked.totalAvailableUsd.toFixed(0)} visible — no fill)`;
            } else {
              const updatedSnap: ForwardOrderbookSideSnapshot = {
                ...sideBookRes.snapshot,
                vwapAsk: walked.vwapAsk,
                levelsUsed: walked.levelsUsed,
                filledFully: walked.filledFully,
                totalAskDepthUsd: walked.totalAvailableUsd,
              };
              if (isRadPick) finalRadBook = updatedSnap;
              else finalDireBook = updatedSnap;

              // Re-evaluate against exact walked VWAP ask while keeping anchor fixed on clean L2 midpoint!
              finalEval = evaluatePolymarketOdds(
                predDetail.radiantProb,
                finalRadBook.vwapAsk,
                finalDireBook.vwapAsk,
                'map',
                riskSettings,
                predDetail.draftResidualLogit,
                predDetail.ensembleStd,
                liveFeat.ratingUncertainty,
                l2MidRad
              );
            }
          }
        }

        const effectiveRecommendation: ForwardLedgerEntry['recommendation'] = executionBlockReason
          ? 'No Edge (Pass)'
          : finalEval.recommendation;
        const effectivePassReason = executionBlockReason ?? finalEval.passReason;

        const isRadBet = effectiveRecommendation === 'Buy Radiant';
        const isDireBet = effectiveRecommendation === 'Buy Dire';
        const pickSide: ForwardLedgerEntry['pickSide'] = isRadBet
          ? 'Radiant'
          : isDireBet
          ? 'Dire'
          : 'Pass';
        const pickTeam = isRadBet
          ? live.radiant_name
          : isDireBet
          ? live.dire_name
          : 'Pass';

        const chosenSideEval = isRadBet
          ? finalEval.radiant
          : isDireBet
          ? finalEval.dire
          : finalEval.radiant.evPct >= finalEval.dire.evPct
          ? finalEval.radiant
          : finalEval.dire;

        const chosenBook = isRadBet ? finalRadBook : isDireBet ? finalDireBook : null;
        const fillPrice = chosenBook ? chosenBook.vwapAsk : null;
        const marketMidForPick = isRadBet
          ? l2MidRad
          : isDireBet
          ? l2MidDire
          : null;
        const slippageCents =
          fillPrice !== null && marketMidForPick !== null
            ? roundTo((fillPrice - marketMidForPick) * 100, 2)
            : null;
        const spreadCents =
          chosenBook && chosenBook.bestBid !== null
            ? roundTo((chosenBook.bestAsk - chosenBook.bestBid) * 100, 2)
            : finalRadBook.bestBid !== null
            ? roundTo((finalRadBook.bestAsk - finalRadBook.bestBid) * 100, 2)
            : null;

        const sortedTeamPair = [normalizeTeamName(live.radiant_name), normalizeTeamName(live.dire_name)]
          .sort()
          .join('_vs_');
        const bucket8h = Math.floor(nowMs / (8 * 3600 * 1000));
        const stableKey = /^\d{6,}$/.test(live.match_id)
          ? `od:${live.match_id}`
          : `${sortedTeamPair}:m${live.map_number || 0}:${bucket8h}`;

        const pick7 = tracker.milestones[7] ?? null;
        const pick8 = tracker.milestones[8] ?? null;
        const pick9 = tracker.milestones[9] ?? null;
        const draftPriceTrajectory: DraftPriceTrajectory = {
          pick7MidRad: pick7 ? roundTo(pick7.midRad, 4) : null,
          pick7At: pick7 ? pick7.at : null,
          pick8MidRad: pick8 ? roundTo(pick8.midRad, 4) : null,
          pick8At: pick8 ? pick8.at : null,
          pick9MidRad: pick9 ? roundTo(pick9.midRad, 4) : null,
          pick9At: pick9 ? pick9.at : null,
          pick10MidRad: roundTo(l2MidRad, 4),
          pick10At: nowMs,
          drift7to10Cents: pick7 ? roundTo((l2MidRad - pick7.midRad) * 100, 2) : null,
          drift8to10Cents: pick8 ? roundTo((l2MidRad - pick8.midRad) * 100, 2) : null,
          drift9to10Cents: pick9 ? roundTo((l2MidRad - pick9.midRad) * 100, 2) : null,
          draftSeconds7to10: pick7 ? Math.max(0, Math.round((nowMs - pick7.at) / 1000)) : null,
        };

        // Part B: Evaluate frozen shadow-bet variants (S1..S4) at $10 flat notional (never touches bankroll or live rules)
        const shadowBets = evaluateShadowVariants({
          l2MidRad,
          draftResidualLogit: predDetail.draftResidualLogit,
          liveBeta: finalEval.appliedDraftBeta ?? this.modelState.learnedBeta,
          radBook: radBookRes.snapshot,
          direBook: direBookRes.snapshot,
          radRawAsks: radBookRes.rawAsks,
          direRawAsks: direBookRes.rawAsks,
          takerFeeRate,
          feeExponent,
        });
        const shadowPartialS2 =
          tracker.partialS2.pick8 || tracker.partialS2.pick9
            ? { pick8: tracker.partialS2.pick8, pick9: tracker.partialS2.pick9 }
            : null;

        // Part A: Log Pick-10 (+0s) snapshot with residual_logit_at_pick10 filled & arm post-pick-10 offsets (+30,+60,+120,+300s)
        const residualAtPick10 = roundTo(predDetail.draftResidualLogit, 4);
        await this.pricePathLogger.appendSnapshot(
          buildPricePathSnapshot({
            tsMs: nowMs,
            matchKey: tracker.matchKey,
            mapNumber: live.map_number ?? null,
            radiantName: live.radiant_name,
            direName: live.dire_name,
            radiantSideConfirmed,
            marketId: market.id,
            stage: 'post_pick10',
            postPick10Sec: 0,
            radHeroes,
            direHeroes,
            hawkDraftClock,
            banCount,
            radBook: radBookRes.snapshot,
            direBook: direBookRes.snapshot,
            midRad: l2MidRad,
            residualLogitAtPick10: residualAtPick10,
          })
        );
        tracker.lastPickedCount = 10;
        tracker.pick10AtMs = nowMs;
        tracker.residualLogitAtPick10 = residualAtPick10;
        tracker.firedPostOffsets.add(0);

        const entry: ForwardLedgerEntry = {
          id: `fwd_${nowMs}_${Math.random().toString(36).slice(2, 7)}`,
          stableKey,
          capturedAt: nowMs,
          gameTimeAtCapture: Math.max(0, Math.round(live.game_time)),
          liveSource: live.source === 'Hawk.live' ? 'Hawk.live' : 'OpenDota',
          matchId: live.match_id,
          leagueName: live.league_name || event.title || 'Pro Dota 2',
          mapNumber: live.map_number ?? null,
          seriesScore: live.series_score ?? null,
          radiantTeamId: resolvedRadTeamId ?? 0,
          direTeamId: resolvedDireTeamId ?? 0,
          radiantName: live.radiant_name,
          direName: live.dire_name,
          radiantHeroes: radHeroes.slice(0, 5),
          direHeroes: direHeroes.slice(0, 5),
          polymarketEventTitle: event.title,
          polymarketMarketLabel: market.label,
          polymarketMarketId: market.id,
          polymarketSwapped: swapped,
          marketMidRad: roundTo(marketMidRad, 4),
          marketMidDire: roundTo(marketMidDire, 4),
          l2MidRad,
          l2MidDire,
          draftPriceTrajectory,
          radiantBook: finalRadBook,
          direBook: finalDireBook,
          takerFeeRate,
          feeExponent,
          feeUsd: 0,
          configSnapshot: {
            minEvPct: this.config.minEvPct,
            kellyMultiplier: this.config.kellyMultiplier,
            maxStakePct: this.config.maxStakePct,
            takerFeeRate,
            feeExponent,
            freezeModel: this.config.freezeModel,
          },
          modelVersionTag: this.modelState.modelVersionTag,
          modelTrainedAt: this.modelState.trainedAt,
          modelPatchName: this.modelState.patchName,
          modelTrainingCount: this.modelState.trainingMatchCount,
          appliedDraftBeta: finalEval.appliedDraftBeta ?? this.modelState.learnedBeta,
          rawModelRadProb: roundTo(predDetail.radiantProb, 4),
          anchoredRadProb: roundTo(finalEval.radiant.modelProb, 4),
          draftResidualLogit: residualAtPick10,
          logisticProb: roundTo(predDetail.logisticProb, 4),
          gbdtProb: roundTo(predDetail.gbdtProb, 4),
          neuralProb: roundTo(predDetail.neuralProb, 4),
          ensembleStd: roundTo(predDetail.ensembleStd, 4),
          recommendation: effectiveRecommendation,
          passReason: effectivePassReason,
          pickSide,
          pickTeam,
          evPct: roundTo(chosenSideEval.evPct, 2),
          edgePct: roundTo(chosenSideEval.edgePct, 2),
          kellyPct: executionBlockReason ? 0 : roundTo(chosenSideEval.quarterKellyPct, 2),
          intendedStakeUsd: 0,
          fillPrice,
          marketMidForPick: marketMidForPick !== null ? roundTo(marketMidForPick, 4) : null,
          slippageCents,
          spreadCents,
          topBookDepthUsd: chosenBook?.askDepth1cUsd ?? finalRadBook.askDepth1cUsd ?? null,
          status: 'pending',
          actualRadiantWin: null,
          settledAt: null,
          settledMatchId: null,
          settlementMethod: null,
          settlementDisagreement: null,
          won: null,
          pnlUsd: 0,
          bankrollBefore: currentBankroll,
          bankrollAfter: currentBankroll,
          shadowBets,
          shadowPartialS2,
        };

        this.entries.push(entry);
        capturedNow++;
      }

      // Part A: Advance post-pick-10 wall-clock price-path milestones (+30, +60, +120, +300s), then stop
      const postNowMs = Date.now();
      for (const tracker of this.pricePathLogger.trackers.values()) {
        if (tracker.pick10AtMs === null) continue;
        const elapsedSec = (postNowMs - tracker.pick10AtMs) / 1000;
        const dueOffsets = PRICE_PATH_POST_OFFSETS_SEC.filter(
          (sec) => sec > 0 && !tracker.firedPostOffsets.has(sec) && elapsedSec >= sec
        );
        if (dueOffsets.length === 0) continue;

        const [rPost, dPost] = await Promise.all([
          fetchClobOrderbookSide(
            tracker.radTokenId,
            50,
            tracker.fallbackMidRad,
            tracker.radGammaBid,
            tracker.radGammaAsk
          ),
          fetchClobOrderbookSide(
            tracker.direTokenId,
            50,
            1 - tracker.fallbackMidRad,
            tracker.direGammaBid,
            tracker.direGammaAsk
          ),
        ]);
        const postMidRad = computeCleanL2MidpointRad(
          rPost.snapshot,
          dPost.snapshot,
          tracker.fallbackMidRad
        );
        for (const offsetSec of dueOffsets) {
          await this.pricePathLogger.appendSnapshot(
            buildPricePathSnapshot({
              tsMs: postNowMs,
              matchKey: tracker.matchKey,
              mapNumber: tracker.mapNumber,
              radiantName: tracker.radiantName,
              direName: tracker.direName,
              radiantSideConfirmed: tracker.radiantSideConfirmed,
              marketId: tracker.marketId,
              stage: 'post_pick10',
              postPick10Sec: offsetSec,
              radHeroes: tracker.lastRadHeroes,
              direHeroes: tracker.lastDireHeroes,
              hawkDraftClock: tracker.lastHawkDraftClock,
              banCount: tracker.lastBanCount,
              radBook: rPost.snapshot,
              direBook: dPost.snapshot,
              midRad: postMidRad,
              residualLogitAtPick10: tracker.residualLogitAtPick10,
            })
          );
          tracker.firedPostOffsets.add(offsetSec);
        }
      }

      // Prune any trackers that just finished +300s
      this.pricePathLogger.pruneStaleTrackers(postNowMs);
      this.runtime.pricePathCount = this.pricePathLogger.getSnapshotCount();

      // Adaptive polling: 2-3s while any matched map is in draft or post-pick-10 logging window, 15s idle
      const anyPostPick10Active = this.pricePathLogger.hasActivePostPick10Trackers(postNowMs);
      const fastPollSec = clampNumber(this.config.pollIntervalSec, 2, 10);
      this.currentPollIntervalSec =
        anyMatchedInDraft || anyPostPick10Active ? fastPollSec : this.idlePollIntervalSec;
      this.runtime.currentPollIntervalSec = this.currentPollIntervalSec;
      this.runtime.draftPollIntervalSec = fastPollSec;
      this.runtime.idlePollIntervalSec = this.idlePollIntervalSec;

      if (capturedNow > 0) {
        this.recomputeBankrollLedger();
        await this.saveToDisk();
      }

      const parts: string[] = [];
      if (matchedDrafts.length === 0) {
        parts.push(`0 Polymarket live maps active (${liveMatches.length} total live lobbies)`);
      } else {
        parts.push(`${matchedDrafts.length} Polymarket live map${matchedDrafts.length === 1 ? '' : 's'} monitored`);
        if (capturedNow > 0) parts.push(`${capturedNow} newly frozen at Pick 10`);
        if (alreadyCaptured > 0) parts.push(`${alreadyCaptured} already locked`);
        if (skippedIncomplete > 0) parts.push(`${skippedIncomplete} still drafting`);
        if (skippedInProgress > 0) parts.push(`${skippedInProgress} past 2m cutoff`);
      }
      parts.push(`next scan ${this.currentPollIntervalSec}s`);
      this.runtime.lastScanNote = parts.join(' · ');

      return { capturedNow, activePolyDrafts: matchedDrafts.length };
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Live scan error';
      this.runtime.lastScanNote = `Scan warning: ${msg}`;
      return { capturedNow: 0, activePolyDrafts: this.runtime.activePolymarketDraftCount };
    }
  }

  public async settlePendingEntriesOnce(): Promise<{ settledNow: number; voidedNow: number }> {
    if (this.settlePromise) return this.settlePromise;
    this.settlePromise = this.runSettlePendingInternal().finally(() => {
      this.settlePromise = null;
    });
    return this.settlePromise;
  }

  private async runSettlePendingInternal(): Promise<{ settledNow: number; voidedNow: number }> {
    await this.loadFromDisk();

    const nowMs = Date.now();
    const pendingEntries = this.entries.filter((e) => e.status === 'pending');
    // Recently settled rows still missing a real OpenDota match ID (or holding legacy synthetic 9000+ Hawk IDs)
    const needsRealMatchIdBackfill = this.entries.filter(
      (e) =>
        e.status === 'settled' &&
        nowMs - e.capturedAt <= 24 * 3600 * 1000 &&
        (e.settledMatchId === null || isSyntheticMatchIdValue(e.settledMatchId))
    );
    this.runtime.lastSettleAt = nowMs;

    // Wait at least 8 minutes after capture before querying resolution
    const eligible = pendingEntries.filter((e) => nowMs - e.capturedAt >= 8 * 60 * 1000);
    if (eligible.length === 0 && needsRealMatchIdBackfill.length === 0) {
      return { settledNow: 0, voidedNow: 0 };
    }

    let settledNow = 0;
    let voidedNow = 0;
    let backfilledIds = 0;

    try {
      // 1. PRIMARY: Settle directly off Polymarket's exact market contract resolution (0 OpenDota API calls!)
      const remainingAfterPoly: ForwardLedgerEntry[] = [];
      const newlySettledByPoly: ForwardLedgerEntry[] = [];
      for (const entry of eligible) {
        const pmRes = await this.deps
          .fetchPolymarketMarketResolution(entry.polymarketMarketId)
          .catch(() => ({
            resolved: false,
            outcome0Won: null as boolean | null,
            closed: false,
            umaResolutionStatus: null as string | null,
          }));

        if (pmRes.resolved && pmRes.outcome0Won !== null) {
          const radiantWon = entry.polymarketSwapped ? !pmRes.outcome0Won : pmRes.outcome0Won;
          entry.status = 'settled';
          entry.actualRadiantWin = radiantWon;
          entry.settledAt = nowMs;
          entry.settledMatchId = null;
          entry.settlementMethod = 'polymarket-resolution';
          settledNow++;
          newlySettledByPoly.push(entry);
        } else {
          remainingAfterPoly.push(entry);
        }
      }

      // 2. Fetch recent OpenDota pro matches once (5m cached) if we need fallback settlement (>75m)
      //    OR real OpenDota settled_match_id backfill for recently settled rows.
      const fallbackEligible = remainingAfterPoly.filter(
        (e) => nowMs - e.capturedAt >= 75 * 60 * 1000
      );
      const backfillTargets = [...newlySettledByPoly, ...needsRealMatchIdBackfill];
      const quota = this.deps.getOpenDotaQuotaStatus();
      const canUseOpenDota =
        (fallbackEligible.length > 0 || backfillTargets.length > 0) &&
        !quota.rateLimited &&
        (quota.remainingDay === null || quota.remainingDay > 20);

      let recentMatches: ProMatchRecord[] = [];
      const byMatchId = new Map<number, ProMatchRecord>();
      if (canUseOpenDota) {
        recentMatches = await this.deps
          .fetchRecentProMatches(120, false)
          .catch(() => [] as ProMatchRecord[]);
        for (const m of recentMatches) {
          if (isRealOpenDotaMatchRecord(m)) {
            byMatchId.set(m.match_id, m);
          }
        }
      }

      const findBestHeroTeamMatch = (
        entry: ForwardLedgerEntry,
        requireRealOpenDotaId: boolean
      ): { match: ProMatchRecord; swapped: boolean; score: number } | null => {
        const captureSec = Math.floor(entry.capturedAt / 1000);
        let bestCandidate: { match: ProMatchRecord; swapped: boolean; score: number; isReal: boolean } | null =
          null;

        for (const m of recentMatches) {
          const isReal = isRealOpenDotaMatchRecord(m);
          if (requireRealOpenDotaId && !isReal) continue;

          const dt = m.start_time - captureSec;
          if (dt < -45 * 60 || dt > 5 * 3600) continue;

          const directTeams =
            teamNamesMatch(entry.radiantName, m.radiant_name) &&
            teamNamesMatch(entry.direName, m.dire_name);
          const swappedTeams =
            teamNamesMatch(entry.radiantName, m.dire_name) &&
            teamNamesMatch(entry.direName, m.radiant_name);
          if (!directTeams && !swappedTeams) continue;

          const directHeroMatch =
            heroOverlapCount(entry.radiantHeroes, m.radiant_heroes) +
            heroOverlapCount(entry.direHeroes, m.dire_heroes);
          const swappedHeroMatch =
            heroOverlapCount(entry.radiantHeroes, m.dire_heroes) +
            heroOverlapCount(entry.direHeroes, m.radiant_heroes);

          const isSwapped = swappedHeroMatch > directHeroMatch;
          const heroScore = Math.max(directHeroMatch, swappedHeroMatch);

          if (heroScore >= 7) {
            // Strictly prefer real OpenDota match IDs over synthetic Hawk fallback records
            const betterThanCurrent =
              !bestCandidate ||
              (isReal && !bestCandidate.isReal) ||
              (isReal === bestCandidate.isReal && heroScore > bestCandidate.score);
            if (betterThanCurrent) {
              bestCandidate = { match: m, swapped: isSwapped, score: heroScore, isReal };
            }
          }
        }
        return bestCandidate;
      };

      // Backfill real OpenDota settled_match_id onto Polymarket-settled & legacy-placeholder rows
      if (recentMatches.length > 0 && backfillTargets.length > 0) {
        const seenIds = new Set<string>();
        for (const entry of backfillTargets) {
          if (seenIds.has(entry.id)) continue;
          seenIds.add(entry.id);
          // Clear any legacy synthetic 9000+ Hawk placeholder ID if present
          if (isSyntheticMatchIdValue(entry.settledMatchId)) {
            entry.settledMatchId = null;
            backfilledIds++;
          }
          const realHit = findBestHeroTeamMatch(entry, true);
          if (realHit && isRealOpenDotaMatchRecord(realHit.match)) {
            entry.settledMatchId = realHit.match.match_id;
            backfilledIds++;
          }
        }
      }

      for (const entry of remainingAfterPoly) {
        let resolved: {
          radiantWin: boolean;
          matchId: number | null;
          method: 'match-id' | 'hero-team-match';
        } | null = null;

        if (canUseOpenDota && nowMs - entry.capturedAt >= 75 * 60 * 1000) {
          if (/^\d{6,}$/.test(entry.matchId)) {
            const numId = Number(entry.matchId);
            const directHit = byMatchId.get(numId);
            if (directHit && isRealOpenDotaMatchRecord(directHit)) {
              resolved = {
                radiantWin: directHit.radiant_win,
                matchId: directHit.match_id,
                method: 'match-id',
              };
            } else if (!isSyntheticMatchIdValue(numId)) {
              const fetched = await this.deps.fetchMatchById(numId).catch(() => null);
              if (fetched && fetched.duration > 300 && isRealOpenDotaMatchRecord(fetched)) {
                resolved = {
                  radiantWin: fetched.radiant_win,
                  matchId: fetched.match_id,
                  method: 'match-id',
                };
              }
            }
          }

          if (!resolved && recentMatches.length > 0) {
            const bestCandidate = findBestHeroTeamMatch(entry, false);
            if (bestCandidate) {
              resolved = {
                radiantWin: bestCandidate.swapped
                  ? !bestCandidate.match.radiant_win
                  : bestCandidate.match.radiant_win,
                // NEVER write synthetic 9000+ Hawk.live placeholder into settledMatchId
                matchId: isRealOpenDotaMatchRecord(bestCandidate.match)
                  ? bestCandidate.match.match_id
                  : null,
                method: 'hero-team-match',
              };
            }
          }
        }

        if (resolved) {
          entry.status = 'settled';
          entry.actualRadiantWin = resolved.radiantWin;
          entry.settledAt = nowMs;
          entry.settledMatchId = resolved.matchId;
          entry.settlementMethod = resolved.method;
          settledNow++;
        } else if (nowMs - entry.capturedAt >= 18 * 3600 * 1000) {
          entry.status = 'void';
          entry.settledAt = nowMs;
          entry.settlementMethod = 'expired-void';
          voidedNow++;
        }
      }

      if (settledNow > 0 || voidedNow > 0 || backfilledIds > 0) {
        this.recomputeBankrollLedger();
        this.refreshLearnedBeta();
        await this.saveToDisk();
      }

      return { settledNow, voidedNow };
    } catch (err) {
      console.error('[ForwardWorker] Auto-settle warning:', err instanceof Error ? err.message : err);
      return { settledNow: 0, voidedNow: 0 };
    }
  }

  public async updateConfig(patch: Partial<ForwardLedgerConfig>): Promise<ForwardLedgerConfig> {
    await this.loadFromDisk();
    let bankrollChanged = false;

    if (typeof patch.enabled === 'boolean') {
      this.config.enabled = patch.enabled;
    }
    if (typeof patch.freezeModel === 'boolean') {
      this.config.freezeModel = patch.freezeModel;
    }
    if (typeof patch.startingBankroll === 'number' && Number.isFinite(patch.startingBankroll)) {
      const next = roundTo(clampNumber(patch.startingBankroll, 10, 1_000_000), 2);
      if (next !== this.config.startingBankroll) {
        this.config.startingBankroll = next;
        bankrollChanged = true;
      }
    }
    if (typeof patch.pollIntervalSec === 'number' && Number.isFinite(patch.pollIntervalSec)) {
      const nextPoll = clampNumber(Math.round(patch.pollIntervalSec), 2, 120);
      if (nextPoll !== this.config.pollIntervalSec) {
        this.config.pollIntervalSec = nextPoll;
        this.runtime.draftPollIntervalSec = clampNumber(nextPoll, 2, 10);
        if (this.running) {
          this.scheduleNextScan();
        }
      }
    }
    if (typeof patch.minEvPct === 'number' && Number.isFinite(patch.minEvPct)) {
      this.config.minEvPct = roundTo(clampNumber(patch.minEvPct, 0, 25), 2);
    }
    if (typeof patch.kellyMultiplier === 'number' && Number.isFinite(patch.kellyMultiplier)) {
      this.config.kellyMultiplier = roundTo(clampNumber(patch.kellyMultiplier, 0.05, 0.5), 3);
    }
    if (typeof patch.maxStakePct === 'number' && Number.isFinite(patch.maxStakePct)) {
      this.config.maxStakePct = roundTo(clampNumber(patch.maxStakePct, 1, 20), 2);
    }

    if (bankrollChanged) {
      this.recomputeBankrollLedger();
    }
    await this.saveToDisk();
    return { ...this.config };
  }

  private getCurrentBankroll(): number {
    if (this.entries.length === 0) return this.config.startingBankroll;
    return this.entries[this.entries.length - 1].bankrollAfter;
  }

  public async getLedgerResponse(): Promise<ForwardLedgerResponse> {
    await this.loadFromDisk();

    const chronological = [...this.entries].sort((a, b) => a.capturedAt - b.capturedAt);
    const settledMaps = chronological.filter(
      (e) => e.status === 'settled' && e.actualRadiantWin !== null
    );
    const pendingEntries = chronological.filter((e) => e.status === 'pending');
    const voidEntries = chronological.filter((e) => e.status === 'void');

    const betsPlaced = chronological.filter((e) => e.pickSide !== 'Pass');
    const betsSettled = betsPlaced.filter((e) => e.status === 'settled' && e.won !== null);
    const betsPending = betsPlaced.filter((e) => e.status === 'pending');
    const betsWon = betsSettled.filter((e) => e.won === true).length;
    const betsLost = betsSettled.length - betsWon;

    const currentBankroll = this.getCurrentBankroll();
    const netPnlUsd = roundTo(currentBankroll - this.config.startingBankroll, 2);
    const netReturnPct =
      this.config.startingBankroll > 0
        ? roundTo((netPnlUsd / this.config.startingBankroll) * 100, 2)
        : 0;

    let totalStakedUsd = 0;
    let peakBankroll = this.config.startingBankroll;
    let maxDrawdownPct = 0;
    let runningExpectedPnl = 0;

    const equityCurve: ForwardEquityPoint[] = [
      {
        idx: 0,
        label: 'Start',
        capturedAt: chronological[0]?.capturedAt ?? this.runtime.startedAt,
        bankroll: roundTo(this.config.startingBankroll, 2),
        pnl: 0,
        cumulativePnl: 0,
        expectedPnl: 0,
        expectedBankroll: roundTo(this.config.startingBankroll, 2),
        stakeUsd: 0,
        pickTeam: 'Initial Bankroll',
        fillPrice: null,
        evPct: 0,
        won: null,
        matchup: `Starting Bankroll ($${Math.round(this.config.startingBankroll).toLocaleString('en-US')})`,
      },
    ];

    for (const e of betsSettled) {
      totalStakedUsd += e.intendedStakeUsd;
      runningExpectedPnl += e.intendedStakeUsd * (e.evPct / 100);
      if (e.bankrollAfter > peakBankroll) peakBankroll = e.bankrollAfter;
      const dd = peakBankroll > 0 ? ((peakBankroll - e.bankrollAfter) / peakBankroll) * 100 : 0;
      if (dd > maxDrawdownPct) maxDrawdownPct = dd;

      const cumulativePnl = roundTo(e.bankrollAfter - this.config.startingBankroll, 2);
      const expectedPnl = roundTo(runningExpectedPnl, 2);
      const dtLabel = new Date(e.capturedAt).toLocaleString('en-US', {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        hour12: false,
      });
      equityCurve.push({
        idx: equityCurve.length,
        label: dtLabel,
        capturedAt: e.capturedAt,
        bankroll: e.bankrollAfter,
        pnl: e.pnlUsd,
        cumulativePnl,
        expectedPnl,
        expectedBankroll: roundTo(this.config.startingBankroll + expectedPnl, 2),
        stakeUsd: e.intendedStakeUsd,
        pickTeam: e.pickTeam,
        fillPrice: e.fillPrice,
        evPct: e.evPct,
        won: e.won,
        matchup: `${e.radiantName} vs ${e.direName}${e.mapNumber ? ` (G${e.mapNumber})` : ''}`,
      });
    }

    const diagnostics = computeBacktestStatisticalDiagnostics({
      mapRecords: settledMaps.map((e) => ({
        modelProb: e.anchoredRadProb,
        marketProb: e.l2MidRad ?? e.marketMidRad,
        outcome: e.actualRadiantWin ? 1 : 0,
      })),
      betRecords: betsSettled.map((e) => ({
        stake: e.intendedStakeUsd,
        pnl: e.pnlUsd,
        expectedEvPct: e.evPct,
      })),
    });

    const slippages = betsPlaced
      .map((e) => e.slippageCents)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    const avgSlippageCents =
      slippages.length > 0
        ? roundTo(slippages.reduce((a, b) => a + b, 0) / slippages.length, 2)
        : null;

    const depths = chronological
      .map((e) => e.topBookDepthUsd)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    const avgAskDepth1cUsd =
      depths.length > 0 ? roundTo(depths.reduce((a, b) => a + b, 0) / depths.length, 2) : null;

    const l2Count = chronological.filter(
      (e) => e.radiantBook.source === 'clob-l2' || e.direBook.source === 'clob-l2'
    ).length;
    const l2CaptureRatePct =
      chronological.length > 0 ? roundTo((l2Count / chronological.length) * 100, 1) : 0;

    const stats: ForwardLedgerStats = {
      totalCaptured: chronological.length,
      pendingCount: pendingEntries.length,
      settledMapsCount: settledMaps.length,
      voidCount: voidEntries.length,
      betsPlacedTotal: betsPlaced.length,
      betsPending: betsPending.length,
      betsSettled: betsSettled.length,
      betsWon,
      betsLost,
      winRatePct: betsSettled.length > 0 ? roundTo((betsWon / betsSettled.length) * 100, 1) : 0,
      currentBankroll: roundTo(currentBankroll, 2),
      netPnlUsd,
      netReturnPct,
      totalStakedUsd: roundTo(totalStakedUsd, 2),
      maxDrawdownPct: roundTo(maxDrawdownPct, 2),
      avgSlippageCents,
      avgAskDepth1cUsd,
      l2CaptureRatePct,
      brierSkillScore: roundTo(diagnostics.brierSkillScore, 4),
      brierPValue: roundTo(diagnostics.brierPValue, 4),
      roiPValue: roundTo(diagnostics.roiPValue, 4),
      sharpeRatio: roundTo(diagnostics.sharpeRatio, 2),
      expectedEvPct: roundTo(diagnostics.expectedEvPct, 2),
      realizedRoiPct: roundTo(diagnostics.realizedRoiPct, 2),
      modelLogLoss: roundTo(diagnostics.modelLogLoss, 4),
      marketLogLoss: roundTo(diagnostics.marketLogLoss, 4),
    };

    const heroNames: Record<number, string> = {};
    if (this.kb) {
      for (const [id, hero] of this.kb.heroMap.entries()) {
        heroNames[id] = hero.localized_name;
      }
    }

    const quota = this.deps.getOpenDotaQuotaStatus();
    const { variants: shadowStats, partialS2: shadowPartialStats } =
      computeShadowVariantStats(chronological);

    return {
      config: { ...this.config },
      modelState: { ...this.modelState },
      runtime: {
        ...this.runtime,
        openDotaRemainingDay: quota.remainingDay,
        openDotaRateLimited: quota.rateLimited,
        adminProtected: this.deps.isAdminProtected(),
        draftPollIntervalSec: clampNumber(this.config.pollIntervalSec, 2, 10),
        idlePollIntervalSec: this.idlePollIntervalSec,
        currentPollIntervalSec: this.currentPollIntervalSec,
        pricePathCount: this.pricePathLogger.getSnapshotCount(),
        pricePathFilePath: this.pricePathLogger.getDisplayPath(),
      },
      stats,
      equityCurve,
      entries: [...chronological].reverse(), // Newest first for table display
      heroNames,
      shadowStats,
      shadowPartialStats,
    };
  }

  public async getGameBoard(forceRefresh = false): Promise<GameBoardResponse> {
    await this.loadFromDisk();
    if (!this.modelState.ready && !this.trainInFlight) {
      void this.retrainModel(false, false);
    }

    const [liveMatches, polyEvents] = await Promise.all([
      this.deps.fetchLiveMatches(forceRefresh).catch(() => [] as LiveOpenDotaMatch[]),
      this.deps.fetchPolymarketEvents(forceRefresh).catch(() => [] as PolymarketEvent[]),
    ]);

    const liveGames: GameBoardLiveItem[] = [];
    const liveEventIds = new Set<string>();

    for (const live of liveMatches) {
      const matched = findMatchingPolymarketEvent(
        live.radiant_name,
        live.dire_name,
        polyEvents,
        'map',
        live.map_number
      );
      if (!matched) continue;

      const { event, market, swapped } = matched;
      liveEventIds.add(event.id);

      const radPlayersRaw = live.players.filter((p) => p.team === 0).slice(0, 5);
      const direPlayersRaw = live.players.filter((p) => p.team === 1).slice(0, 5);
      const radHeroes = radPlayersRaw.map((p) => p.hero_id).filter((h) => h > 0);
      const direHeroes = direPlayersRaw.map((p) => p.hero_id).filter((h) => h > 0);
      const pickedCount = radHeroes.length + direHeroes.length;

      const resolvedRadTeamId =
        live.radiant_team_id || matchProTeamByName(live.radiant_name, this.teams)?.team_id || 0;
      const resolvedDireTeamId =
        live.dire_team_id || matchProTeamByName(live.dire_name, this.teams)?.team_id || 0;

      const marketMidRad = roundTo(clampNumber(swapped ? market.prices[1] : market.prices[0], 0.01, 0.99), 4);
      const marketMidDire = roundTo(clampNumber(swapped ? market.prices[0] : market.prices[1], 0.01, 0.99), 4);

      const radTokenId = market.clobTokenIds ? (swapped ? market.clobTokenIds[1] : market.clobTokenIds[0]) : null;
      const direTokenId = market.clobTokenIds ? (swapped ? market.clobTokenIds[0] : market.clobTokenIds[1]) : null;
      const radBestBid = !swapped ? market.bestBid : market.bestAsk !== null ? roundTo(1 - market.bestAsk, 4) : null;
      const radBestAsk = !swapped ? market.bestAsk : market.bestBid !== null ? roundTo(1 - market.bestBid, 4) : null;
      const direBestBid = swapped ? market.bestBid : market.bestAsk !== null ? roundTo(1 - market.bestAsk, 4) : null;
      const direBestAsk = swapped ? market.bestAsk : market.bestBid !== null ? roundTo(1 - market.bestBid, 4) : null;

      let quickModelRadProb: number | null = null;
      let quickRecommendation: GameBoardLiveItem['quickRecommendation'] = null;
      let quickEvPct: number | null = null;

      if (this.modelState.ready && this.kb) {
        const radSlots: PlayerSlotAssignment[] = Array.from({ length: 5 }, (_, i) => ({
          accountId: radPlayersRaw[i]?.account_id ?? null,
          playerName: radPlayersRaw[i]?.name || `Radiant ${i + 1}`,
          heroId: radPlayersRaw[i]?.hero_id > 0 ? radPlayersRaw[i].hero_id : null,
        }));
        const direSlots: PlayerSlotAssignment[] = Array.from({ length: 5 }, (_, i) => ({
          accountId: direPlayersRaw[i]?.account_id ?? null,
          playerName: direPlayersRaw[i]?.name || `Dire ${i + 1}`,
          heroId: direPlayersRaw[i]?.hero_id > 0 ? direPlayersRaw[i].hero_id : null,
        }));

        const feat = buildLiveMatchFeatures(
          {
            radiantTeamId: resolvedRadTeamId || null,
            direTeamId: resolvedDireTeamId || null,
            radiantProfile: null,
            direProfile: null,
            headToHead: null,
            radiantSlots: radSlots,
            direSlots: direSlots,
            livePlayerPerf: {},
            liveHeroMatchups: {},
          },
          this.kb
        );

        const detail = this.neuralNet.predictDetail(feat.featureVector);
        const askRad = radBestAsk ?? Math.min(0.99, marketMidRad + 0.01);
        const askDire = direBestAsk ?? Math.min(0.99, marketMidDire + 0.01);
        const hasFullDraft = radHeroes.length === 5 && direHeroes.length === 5;
        const marketTakerFeeRate =
          typeof market.takerFeeRate === 'number' && Number.isFinite(market.takerFeeRate)
            ? market.takerFeeRate
            : DEFAULT_RISK_SETTINGS.takerFeeRate ?? 0.05;
        const marketFeeExponent =
          typeof market.feeExponent === 'number' && Number.isFinite(market.feeExponent)
            ? market.feeExponent
            : DEFAULT_RISK_SETTINGS.feeExponent ?? 1;
        const evalRes = evaluatePolymarketOdds(
          detail.radiantProb,
          askRad,
          askDire,
          market.marketType,
          {
            ...DEFAULT_RISK_SETTINGS,
            draftResidualBeta: this.modelState.learnedBeta,
            minEvPct: this.config.minEvPct,
            kellyMultiplier: this.config.kellyMultiplier,
            maxStakePct: this.config.maxStakePct,
            takerFeePct: 0,
            takerFeeRate: marketTakerFeeRate,
            feeExponent: marketFeeExponent,
          },
          hasFullDraft && market.marketType === 'map' ? detail.draftResidualLogit : null,
          detail.ensembleStd,
          feat.ratingUncertainty,
          marketMidRad
        );
        quickModelRadProb = roundTo(evalRes.radiant.modelProb, 4);
        if (hasFullDraft && market.marketType === 'map' && live.game_time <= 120) {
          quickRecommendation = evalRes.recommendation;
          quickEvPct = roundTo(evalRes.bestEvPct, 2);
        }
      }

      liveGames.push({
        id: `live_${live.match_id}_${market.id}`,
        matchId: live.match_id,
        source: live.source === 'Hawk.live' ? 'Hawk.live' : 'OpenDota',
        leagueName: live.league_name || event.title || 'Pro Dota 2',
        mapNumber: live.map_number ?? null,
        seriesScore: live.series_score ?? null,
        bestOf: live.best_of ?? null,
        gameTime: Math.max(0, Math.round(live.game_time)),
        radiantTeamId: resolvedRadTeamId,
        direTeamId: resolvedDireTeamId,
        radiantName: live.radiant_name,
        direName: live.dire_name,
        radiantScore: live.radiant_score,
        direScore: live.dire_score,
        radiantLead: live.radiant_lead,
        radiantHeroes: radHeroes,
        direHeroes: direHeroes,
        radiantPlayers: Array.from({ length: 5 }, (_, i) => ({
          accountId: radPlayersRaw[i]?.account_id ?? null,
          name: radPlayersRaw[i]?.name || `Radiant ${i + 1}`,
          heroId: radPlayersRaw[i]?.hero_id || 0,
        })),
        direPlayers: Array.from({ length: 5 }, (_, i) => ({
          accountId: direPlayersRaw[i]?.account_id ?? null,
          name: direPlayersRaw[i]?.name || `Dire ${i + 1}`,
          heroId: direPlayersRaw[i]?.hero_id || 0,
        })),
        pickedCount,
        polymarketEventTitle: event.title,
        polymarketMarketLabel: market.label,
        polymarketMarketId: market.id,
        marketType: market.marketType,
        marketMidRad,
        marketMidDire,
        radTokenId,
        direTokenId,
        radBestBid,
        radBestAsk,
        direBestBid,
        direBestAsk,
        liquidity: market.liquidity,
        volume: market.volume,
        takerFeeRate: market.takerFeeRate ?? DEFAULT_RISK_SETTINGS.takerFeeRate ?? 0.05,
        feeExponent: market.feeExponent ?? DEFAULT_RISK_SETTINGS.feeExponent ?? 1,
        quickModelRadProb,
        quickRecommendation,
        quickEvPct,
      });
    }

    // Build upcoming Polymarket games board (all active Polymarket Dota 2 events)
    const upcomingGames: GameBoardUpcomingItem[] = [];
    for (const ev of polyEvents) {
      if (ev.markets.length === 0) continue;
      const primary = ev.markets[0];
      const [teamAName, teamBName] = primary.outcomes;
      const teamA = matchProTeamByName(teamAName, this.teams);
      const teamB = matchProTeamByName(teamBName, this.teams);
      const teamAId = teamA?.team_id ?? 0;
      const teamBId = teamB?.team_id ?? 0;

      let teamAElo = teamA?.rating ?? 1200;
      let teamBElo = teamB?.rating ?? 1200;
      let teamAWinRate = 0.5;
      let teamBWinRate = 0.5;
      let preDraftTeamAProb = 1 / (1 + Math.pow(10, (teamBElo - teamAElo) / 400));

      if (this.modelState.ready && this.kb) {
        const emptySlots: PlayerSlotAssignment[] = Array.from({ length: 5 }, (_, i) => ({
          accountId: null,
          playerName: `Player ${i + 1}`,
          heroId: null,
        }));
        const feat = buildLiveMatchFeatures(
          {
            radiantTeamId: teamAId || null,
            direTeamId: teamBId || null,
            radiantProfile: null,
            direProfile: null,
            headToHead: null,
            radiantSlots: emptySlots,
            direSlots: emptySlots,
            livePlayerPerf: {},
            liveHeroMatchups: {},
          },
          this.kb
        );
        teamAElo = Math.round(feat.teamSummary.radiantElo);
        teamBElo = Math.round(feat.teamSummary.direElo);
        teamAWinRate = roundTo(feat.teamSummary.radiantSeasonWinRate, 4);
        teamBWinRate = roundTo(feat.teamSummary.direSeasonWinRate, 4);
        preDraftTeamAProb = roundTo(this.neuralNet.predictDetail(feat.featureVector).radiantProb, 4);
      }

      const markets = ev.markets.map((m) => {
        const aligned = teamNamesMatch(m.outcomes[0], teamAName);
        const priceA = aligned ? m.prices[0] : m.prices[1];
        const priceB = aligned ? m.prices[1] : m.prices[0];
        const tokenA = m.clobTokenIds ? (aligned ? m.clobTokenIds[0] : m.clobTokenIds[1]) : null;
        const tokenB = m.clobTokenIds ? (aligned ? m.clobTokenIds[1] : m.clobTokenIds[0]) : null;
        const bestBidA = aligned
          ? m.bestBid
          : m.bestAsk !== null
          ? roundTo(1 - m.bestAsk, 4)
          : null;
        const bestAskA = aligned
          ? m.bestAsk
          : m.bestBid !== null
          ? roundTo(1 - m.bestBid, 4)
          : null;
        return {
          id: m.id,
          label: m.label,
          marketType: m.marketType,
          priceA: roundTo(priceA, 4),
          priceB: roundTo(priceB, 4),
          tokenA,
          tokenB,
          bestBidA,
          bestAskA,
          liquidity: m.liquidity,
          volume: m.volume,
          takerFeeRate: m.takerFeeRate ?? DEFAULT_RISK_SETTINGS.takerFeeRate ?? 0.05,
          feeExponent: m.feeExponent ?? DEFAULT_RISK_SETTINGS.feeExponent ?? 1,
        };
      });

      const totalLiquidity = markets.reduce((acc, m) => acc + m.liquidity, 0);
      const totalVolume = markets.reduce((acc, m) => acc + m.volume, 0);

      upcomingGames.push({
        id: `ev_${ev.id}`,
        eventId: ev.id,
        eventTitle: ev.title,
        startTime: ev.startTime,
        teamAName,
        teamBName,
        teamAId,
        teamBId,
        teamAElo,
        teamBElo,
        teamAWinRate,
        teamBWinRate,
        preDraftTeamAProb,
        markets,
        totalLiquidity: roundTo(totalLiquidity, 2),
        totalVolume: roundTo(totalVolume, 2),
      });
    }

    upcomingGames.sort((a, b) => {
      const aLive = liveEventIds.has(a.eventId) ? 1 : 0;
      const bLive = liveEventIds.has(b.eventId) ? 1 : 0;
      if (aLive !== bLive) return bLive - aLive;
      const ta = a.startTime ? Date.parse(a.startTime) : Number.MAX_SAFE_INTEGER;
      const tb = b.startTime ? Date.parse(b.startTime) : Number.MAX_SAFE_INTEGER;
      if (Number.isFinite(ta) && Number.isFinite(tb) && ta !== tb) return ta - tb;
      return b.totalLiquidity - a.totalLiquidity;
    });

    const heroes: GameBoardHeroMeta[] = this.heroes.map((h) => ({
      id: h.id,
      localized_name: h.localized_name,
      primary_attr: h.primary_attr,
      roles: h.roles,
      img: h.img,
    }));

    const quota = this.deps.getOpenDotaQuotaStatus();
    return {
      fetchedAt: Date.now(),
      modelReady: this.modelState.ready,
      modelVersionTag: this.modelState.modelVersionTag,
      patchName: this.modelState.patchName,
      learnedBeta: this.modelState.learnedBeta,
      mapSideStats: this.kb?.mapSideStats ?? null,
      liveGames,
      upcomingGames,
      heroes,
      dataSource: quota.rateLimited ? 'Hawk.live + Seed Backup Cache' : 'Hawk.live + OpenDota',
    };
  }

  public async evaluateGameDetail(req: GameEvaluationRequest): Promise<GameEvaluationResponse> {
    await this.loadFromDisk();
    if (!this.modelState.ready || !this.kb) {
      await this.retrainModel(false, false);
    }
    if (!this.modelState.ready || !this.kb) {
      throw new Error('Model is still initializing. Please try again in a few seconds.');
    }

    const radiantName = String(req.radiantName || 'Radiant').trim().slice(0, 80);
    const direName = String(req.direName || 'Dire').trim().slice(0, 80);

    const resolvedRadTeamId =
      (typeof req.radiantTeamId === 'number' && req.radiantTeamId > 0 ? req.radiantTeamId : null) ??
      matchProTeamByName(radiantName, this.teams)?.team_id ??
      null;
    const resolvedDireTeamId =
      (typeof req.direTeamId === 'number' && req.direTeamId > 0 ? req.direTeamId : null) ??
      matchProTeamByName(direName, this.teams)?.team_id ??
      null;

    const cleanHeroes = (arr: unknown): number[] =>
      Array.isArray(arr)
        ? arr
            .slice(0, 5)
            .map((v) => Number(v))
            .filter((n) => Number.isInteger(n) && n >= 0 && n <= 1000)
        : [];

    const radHeroIds = cleanHeroes(req.radiantHeroes);
    const direHeroIds = cleanHeroes(req.direHeroes);

    const radSlots: PlayerSlotAssignment[] = Array.from({ length: 5 }, (_, i) => {
      const p = req.radiantPlayers?.[i];
      const h = radHeroIds[i] || p?.heroId || 0;
      return {
        accountId: typeof p?.accountId === 'number' && p.accountId > 0 ? p.accountId : null,
        playerName: String(p?.name || `Radiant ${i + 1}`).slice(0, 60),
        heroId: h > 0 ? h : null,
      };
    });
    const direSlots: PlayerSlotAssignment[] = Array.from({ length: 5 }, (_, i) => {
      const p = req.direPlayers?.[i];
      const h = direHeroIds[i] || p?.heroId || 0;
      return {
        accountId: typeof p?.accountId === 'number' && p.accountId > 0 ? p.accountId : null,
        playerName: String(p?.name || `Dire ${i + 1}`).slice(0, 60),
        heroId: h > 0 ? h : null,
      };
    });

    const draftCacheKey = [
      this.modelState.modelVersionTag,
      resolvedRadTeamId ?? radiantName,
      resolvedDireTeamId ?? direName,
      radSlots.map((s) => `${s.accountId ?? 0}_${s.heroId ?? 0}`).join(','),
      direSlots.map((s) => `${s.accountId ?? 0}_${s.heroId ?? 0}`).join(','),
    ].join('|');

    let cachedStatic = this.staticDraftCache.get(draftCacheKey);
    if (!cachedStatic) {
      const builtFeat = buildLiveMatchFeatures(
        {
          radiantTeamId: resolvedRadTeamId,
          direTeamId: resolvedDireTeamId,
          radiantProfile: null,
          direProfile: null,
          headToHead: null,
          radiantSlots: radSlots,
          direSlots: direSlots,
          livePlayerPerf: {},
          liveHeroMatchups: {},
        },
        this.kb
      );
      const builtExplained = this.neuralNet.explainPrediction(
        builtFeat.featureVector,
        builtFeat.featureMap
      );
      cachedStatic = { liveFeat: builtFeat, explained: builtExplained };
      if (this.staticDraftCache.size >= 150) {
        const oldestKey = this.staticDraftCache.keys().next().value;
        if (oldestKey) this.staticDraftCache.delete(oldestKey);
      }
      this.staticDraftCache.set(draftCacheKey, cachedStatic);
    }

    const { liveFeat, explained } = cachedStatic;
    const detail = explained.detail;

    const marketMidRad = clampNumber(
      typeof req.marketMidRad === 'number' && Number.isFinite(req.marketMidRad)
        ? req.marketMidRad
        : 0.5,
      0.01,
      0.99
    );
    const marketMidDire = clampNumber(
      typeof req.marketMidDire === 'number' && Number.isFinite(req.marketMidDire)
        ? req.marketMidDire
        : 1 - marketMidRad,
      0.01,
      0.99
    );

    const bankrollUsd = clampNumber(
      typeof req.bankrollUsd === 'number' && Number.isFinite(req.bankrollUsd)
        ? req.bankrollUsd
        : this.getCurrentBankroll(),
      10,
      1_000_000
    );

    const marketType: 'map' | 'series' = req.marketType === 'series' ? 'series' : 'map';
    const hasFullDraft =
      radSlots.filter((s) => s.heroId && s.heroId > 0).length === 5 &&
      direSlots.filter((s) => s.heroId && s.heroId > 0).length === 5;

    const safeRadToken =
      typeof req.radTokenId === 'string' && TOKEN_ID_RE.test(req.radTokenId) ? req.radTokenId : null;
    const safeDireToken =
      typeof req.direTokenId === 'string' && TOKEN_ID_RE.test(req.direTokenId) ? req.direTokenId : null;

    const [radBookRes, direBookRes] = await Promise.all([
      fetchClobOrderbookSide(
        safeRadToken,
        Math.max(25, bankrollUsd * 0.05),
        marketMidRad,
        typeof req.radBestBid === 'number' ? req.radBestBid : null,
        typeof req.radBestAsk === 'number' ? req.radBestAsk : null
      ),
      fetchClobOrderbookSide(
        safeDireToken,
        Math.max(25, bankrollUsd * 0.05),
        marketMidDire,
        typeof req.direBestBid === 'number' ? req.direBestBid : null,
        typeof req.direBestAsk === 'number' ? req.direBestAsk : null
      ),
    ]);

    const takerFeeRate =
      typeof req.takerFeeRate === 'number' && Number.isFinite(req.takerFeeRate)
        ? clampNumber(req.takerFeeRate, 0, 0.25)
        : DEFAULT_RISK_SETTINGS.takerFeeRate ?? 0.05;
    const feeExponent =
      typeof req.feeExponent === 'number' && Number.isFinite(req.feeExponent)
        ? clampNumber(req.feeExponent, 0, 4)
        : DEFAULT_RISK_SETTINGS.feeExponent ?? 1;

    // Anchor draft-residual model strictly on clean L2 midpoint — never on slipped ask VWAP
    const l2MidRad = computeCleanL2MidpointRad(radBookRes.snapshot, direBookRes.snapshot, marketMidRad);

    const riskSettings: BettingRiskSettings = {
      ...DEFAULT_RISK_SETTINGS,
      draftResidualBeta: this.modelState.learnedBeta,
      minEvPct: this.config.minEvPct,
      kellyMultiplier: this.config.kellyMultiplier,
      maxStakePct: this.config.maxStakePct,
      takerFeePct: 0,
      takerFeeRate,
      feeExponent,
    };

    const evalRes = evaluatePolymarketOdds(
      detail.radiantProb,
      radBookRes.snapshot.vwapAsk,
      direBookRes.snapshot.vwapAsk,
      marketType,
      riskSettings,
      hasFullDraft && marketType === 'map' ? detail.draftResidualLogit : null,
      detail.ensembleStd,
      liveFeat.ratingUncertainty,
      l2MidRad
    );

    // Strict live pre-2:00 tradeable signal gate: ONLY real, complete 10-hero drafts
    // on single-map markets before the 2:00 cutoff can generate a Buy signal & Kelly stake.
    const isLive = req.isLive === true;
    const isCustomDraft = req.isCustomDraft === true;
    const gameTime = typeof req.gameTime === 'number' && Number.isFinite(req.gameTime) ? req.gameTime : null;

    let displayOnlyReason: string | null = null;
    if (!isLive) {
      displayOnlyReason = 'Upcoming pre-draft matchup — Display Only (no Buy signal before Pick 10)';
    } else if (isCustomDraft) {
      displayOnlyReason = 'Hypothetical custom draft — Display Only (priced against current market)';
    } else if (marketType !== 'map') {
      displayOnlyReason = 'Series market — Display Only (model calibrated for single-map Pick-10 entries)';
    } else if (!hasFullDraft) {
      displayOnlyReason = 'Draft incomplete (<10 heroes locked) — Display Only until Pick 10';
    } else if (gameTime === null || gameTime > 120) {
      displayOnlyReason = 'Past 2:00 post-draft cutoff — Display Only (in-game clock expired)';
    }

    const isTradeableSignal = displayOnlyReason === null;

    // Also block Buy signals if live CLOB L2 orderbook is unavailable or lacks depth
    let finalRecommendation = evalRes.recommendation;
    let finalPassReason = evalRes.passReason;
    let finalRadKellyPct = evalRes.radiant.quarterKellyPct;
    let finalDireKellyPct = evalRes.dire.quarterKellyPct;

    if (!isTradeableSignal) {
      finalRecommendation = 'No Edge (Pass)';
      finalPassReason = displayOnlyReason;
      finalRadKellyPct = 0;
      finalDireKellyPct = 0;
    } else if (finalRecommendation !== 'No Edge (Pass)') {
      const chosenBook =
        finalRecommendation === 'Buy Radiant' ? radBookRes.snapshot : direBookRes.snapshot;
      if (chosenBook.source !== 'clob-l2') {
        finalRecommendation = 'No Edge (Pass)';
        finalPassReason = 'Live CLOB L2 orderbook unavailable (no fabricated fills)';
        finalRadKellyPct = 0;
        finalDireKellyPct = 0;
      } else if (
        typeof chosenBook.totalAskDepthUsd === 'number' &&
        chosenBook.totalAskDepthUsd < 5
      ) {
        finalRecommendation = 'No Edge (Pass)';
        finalPassReason = `Thin L2 book (<$5 visible ask depth)`;
        finalRadKellyPct = 0;
        finalDireKellyPct = 0;
      }
    }

    const activeKellyPct =
      finalRecommendation === 'Buy Radiant'
        ? finalRadKellyPct
        : finalRecommendation === 'Buy Dire'
        ? finalDireKellyPct
        : 0;

    const confidence: GameEvaluationResponse['confidence'] =
      !hasFullDraft
        ? 'Low'
        : detail.ensembleStd < 0.035 && liveFeat.ratingUncertainty < 0.4
        ? 'High'
        : detail.ensembleStd < 0.065
        ? 'Moderate'
        : 'Low';

    return {
      evaluatedAt: Date.now(),
      modelVersionTag: this.modelState.modelVersionTag,
      patchName: this.modelState.patchName,
      appliedDraftBeta: evalRes.appliedDraftBeta ?? this.modelState.learnedBeta,
      hasFullDraft,
      isTradeableSignal,
      displayOnlyReason,
      takerFeeRate,
      radiantTeamId: resolvedRadTeamId,
      direTeamId: resolvedDireTeamId,
      radiantName,
      direName,
      rawModelRadProb: roundTo(detail.radiantProb, 4),
      rawModelDireProb: roundTo(1 - detail.radiantProb, 4),
      anchoredRadProb: roundTo(evalRes.radiant.modelProb, 4),
      anchoredDireProb: roundTo(evalRes.dire.modelProb, 4),
      logisticProb: roundTo(detail.logisticProb, 4),
      gbdtProb: roundTo(detail.gbdtProb, 4),
      neuralProb: roundTo(detail.neuralProb, 4),
      ensembleStd: roundTo(detail.ensembleStd, 4),
      ratingUncertainty: roundTo(liveFeat.ratingUncertainty, 4),
      draftResidualLogit: roundTo(detail.draftResidualLogit, 4),
      confidence,
      radiantBook: radBookRes.snapshot,
      direBook: direBookRes.snapshot,
      marketMidRad: roundTo(l2MidRad, 4),
      marketMidDire: roundTo(1 - l2MidRad, 4),
      recommendation: finalRecommendation,
      passReason: finalPassReason,
      bestEvPct: roundTo(evalRes.bestEvPct, 2),
      radiantEvPct: roundTo(evalRes.radiant.evPct, 2),
      direEvPct: roundTo(evalRes.dire.evPct, 2),
      radiantEdgePct: roundTo(evalRes.radiant.edgePct, 2),
      direEdgePct: roundTo(evalRes.dire.edgePct, 2),
      radiantKellyPct: roundTo(finalRadKellyPct, 2),
      direKellyPct: roundTo(finalDireKellyPct, 2),
      recommendedStakeUsd: roundTo((bankrollUsd * activeKellyPct) / 100, 2),
      attributions: explained.attributions,
      radiantSynergyPairs: liveFeat.radiantSynergyPairs,
      direSynergyPairs: liveFeat.direSynergyPairs,
      topCounters: liveFeat.topCounters,
      playerEvaluations: liveFeat.playerEvaluations,
      teamSummary: liveFeat.teamSummary,
    };
  }

  public async exportCsv(): Promise<string> {
    await this.loadFromDisk();
    const headers = [
      'captured_at_iso',
      'game_time_sec',
      'live_source',
      'league_name',
      'match_id',
      'map_number',
      'radiant_name',
      'dire_name',
      'polymarket_market',
      'model_version',
      'model_patch',
      'applied_beta',
      'raw_model_rad_prob',
      'anchored_rad_prob',
      'draft_residual_logit',
      'market_mid_rad',
      'l2_mid_rad',
      'pick7_mid_rad',
      'pick8_mid_rad',
      'pick9_mid_rad',
      'pick10_mid_rad',
      'drift_7_to_10_cents',
      'draft_sec_7_to_10',
      'rad_l2_best_bid',
      'rad_l2_best_ask',
      'rad_l2_vwap_ask',
      'rad_depth_1c_usd',
      'dire_l2_best_bid',
      'dire_l2_best_ask',
      'dire_l2_vwap_ask',
      'dire_depth_1c_usd',
      'price_source',
      'taker_fee_rate',
      'fee_usd',
      'recommendation',
      'pick_side',
      'pick_team',
      'ev_pct',
      'edge_pct',
      'kelly_pct',
      'stake_usd',
      'fill_price',
      'slippage_cents',
      'spread_cents',
      'pass_reason',
      'config_min_ev_pct',
      'config_kelly_mult',
      'config_freeze_model',
      'status',
      'actual_radiant_win',
      'won',
      'pnl_usd',
      'bankroll_after',
      'settled_match_id',
      'settlement_method',
      // Part B: Frozen shadow-bet columns (S1..S4 + optional Pick 8 / Pick 9 S2)
      'shadow_S1_side',
      'shadow_S1_price',
      'shadow_S1_ev_pct',
      'shadow_S1_skip_reason',
      'shadow_S1_won',
      'shadow_S1_pnl_usd',
      'shadow_S2_side',
      'shadow_S2_price',
      'shadow_S2_ev_pct',
      'shadow_S2_skip_reason',
      'shadow_S2_won',
      'shadow_S2_pnl_usd',
      'shadow_S3_side',
      'shadow_S3_price',
      'shadow_S3_ev_pct',
      'shadow_S3_skip_reason',
      'shadow_S3_won',
      'shadow_S3_pnl_usd',
      'shadow_S4_side',
      'shadow_S4_price',
      'shadow_S4_ev_pct',
      'shadow_S4_skip_reason',
      'shadow_S4_won',
      'shadow_S4_pnl_usd',
      'shadow_S2_p8_exploratory_side',
      'shadow_S2_p8_exploratory_price',
      'shadow_S2_p8_exploratory_ev_pct',
      'shadow_S2_p8_exploratory_skip_reason',
      'shadow_S2_p8_exploratory_won',
      'shadow_S2_p8_exploratory_pnl_usd',
      'shadow_S2_p9_exploratory_side',
      'shadow_S2_p9_exploratory_price',
      'shadow_S2_p9_exploratory_ev_pct',
      'shadow_S2_p9_exploratory_skip_reason',
      'shadow_S2_p9_exploratory_won',
      'shadow_S2_p9_exploratory_pnl_usd',
    ];

    const shadowCols = (s: ShadowBetResult | null | undefined): string[] => [
      escapeCsvCell(s?.side ?? '', true),
      escapeCsvCell(s?.price ?? ''),
      escapeCsvCell(s?.evPct ?? ''),
      escapeCsvCell(s?.skipReason ?? '', true),
      escapeCsvCell(s ? (s.won === null ? '' : s.won ? 'WIN' : 'LOSS') : ''),
      escapeCsvCell(s ? s.pnlUsd : ''),
    ];

    const rows = [headers.join(',')];
    for (const e of this.entries) {
      const priceSource =
        e.pickSide === 'Dire' ? e.direBook.source : e.radiantBook.source;
      const traj = e.draftPriceTrajectory;
      const line = [
        escapeCsvCell(new Date(e.capturedAt).toISOString()),
        escapeCsvCell(e.gameTimeAtCapture),
        escapeCsvCell(e.liveSource, true),
        escapeCsvCell(e.leagueName, true),
        escapeCsvCell(e.matchId, true),
        escapeCsvCell(e.mapNumber ?? ''),
        escapeCsvCell(e.radiantName, true),
        escapeCsvCell(e.direName, true),
        escapeCsvCell(`${e.polymarketEventTitle} - ${e.polymarketMarketLabel}`, true),
        escapeCsvCell(e.modelVersionTag, true),
        escapeCsvCell(e.modelPatchName, true),
        escapeCsvCell(e.appliedDraftBeta),
        escapeCsvCell(e.rawModelRadProb),
        escapeCsvCell(e.anchoredRadProb),
        escapeCsvCell(e.draftResidualLogit),
        escapeCsvCell(e.marketMidRad),
        escapeCsvCell(e.l2MidRad ?? e.marketMidRad),
        escapeCsvCell(traj?.pick7MidRad ?? ''),
        escapeCsvCell(traj?.pick8MidRad ?? ''),
        escapeCsvCell(traj?.pick9MidRad ?? ''),
        escapeCsvCell(traj?.pick10MidRad ?? (e.l2MidRad ?? e.marketMidRad)),
        escapeCsvCell(traj?.drift7to10Cents ?? ''),
        escapeCsvCell(traj?.draftSeconds7to10 ?? ''),
        escapeCsvCell(e.radiantBook.bestBid ?? ''),
        escapeCsvCell(e.radiantBook.bestAsk),
        escapeCsvCell(e.radiantBook.vwapAsk),
        escapeCsvCell(e.radiantBook.askDepth1cUsd ?? ''),
        escapeCsvCell(e.direBook.bestBid ?? ''),
        escapeCsvCell(e.direBook.bestAsk),
        escapeCsvCell(e.direBook.vwapAsk),
        escapeCsvCell(e.direBook.askDepth1cUsd ?? ''),
        escapeCsvCell(priceSource, true),
        escapeCsvCell(e.takerFeeRate ?? DEFAULT_RISK_SETTINGS.takerFeeRate ?? 0.05),
        escapeCsvCell(e.feeUsd ?? 0),
        escapeCsvCell(e.recommendation, true),
        escapeCsvCell(e.pickSide, true),
        escapeCsvCell(e.pickTeam, true),
        escapeCsvCell(e.evPct),
        escapeCsvCell(e.edgePct),
        escapeCsvCell(e.kellyPct),
        escapeCsvCell(e.intendedStakeUsd),
        escapeCsvCell(e.fillPrice ?? ''),
        escapeCsvCell(e.slippageCents ?? ''),
        escapeCsvCell(e.spreadCents ?? ''),
        escapeCsvCell(e.passReason ?? '', true),
        escapeCsvCell(e.configSnapshot?.minEvPct ?? ''),
        escapeCsvCell(e.configSnapshot?.kellyMultiplier ?? ''),
        escapeCsvCell(e.configSnapshot ? String(e.configSnapshot.freezeModel) : ''),
        escapeCsvCell(e.status, true),
        escapeCsvCell(e.actualRadiantWin === null ? '' : e.actualRadiantWin ? 'Radiant' : 'Dire'),
        escapeCsvCell(e.won === null ? '' : e.won ? 'WIN' : 'LOSS'),
        escapeCsvCell(e.pnlUsd),
        escapeCsvCell(e.bankrollAfter),
        escapeCsvCell(isSyntheticMatchIdValue(e.settledMatchId) ? '' : (e.settledMatchId ?? '')),
        escapeCsvCell(e.settlementMethod ?? '', true),
        ...shadowCols(e.shadowBets?.S1),
        ...shadowCols(e.shadowBets?.S2),
        ...shadowCols(e.shadowBets?.S3),
        ...shadowCols(e.shadowBets?.S4),
        ...shadowCols(e.shadowPartialS2?.pick8),
        ...shadowCols(e.shadowPartialS2?.pick9),
      ];
      rows.push(line.join(','));
    }

    return rows.join('\n');
  }

  public async exportPricePathCsv(): Promise<string> {
    await this.loadFromDisk();
    return this.pricePathLogger.exportCsv();
  }
}
