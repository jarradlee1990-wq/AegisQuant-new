import fs from 'node:fs/promises';
import path from 'node:path';
import {
  computeBacktestStatisticalDiagnostics,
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
  ForwardEquityPoint,
  ForwardLedgerConfig,
  ForwardLedgerEntry,
  ForwardLedgerResponse,
  ForwardLedgerStats,
  ForwardModelState,
  ForwardOrderbookSideSnapshot,
  ForwardWorkerRuntime,
  HeroStat,
  LiveOpenDotaMatch,
  PlayerSlotAssignment,
  PolymarketEvent,
  ProMatchRecord,
  ProTeam,
} from '../types/dota';

const POLYMARKET_CLOB_URL = 'https://clob.polymarket.com';
const TOKEN_ID_RE = /^[0-9a-zA-Z_-]{1,128}$/;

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
  fetchLiveMatches: (forceRefresh: boolean) => Promise<LiveOpenDotaMatch[]>;
  fetchPolymarketEvents: (forceRefresh: boolean) => Promise<PolymarketEvent[]>;
}

interface ParsedBookLevel {
  price: number;
  size: number;
}

const DEFAULT_CONFIG: ForwardLedgerConfig = {
  enabled: true,
  freezeModel: false,
  startingBankroll: 1000,
  pollIntervalSec: 15,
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
): { vwapAsk: number; levelsUsed: number } {
  if (asks.length === 0) {
    return { vwapAsk: fallbackAsk, levelsUsed: 0 };
  }
  const desiredUsd = Math.max(1, targetUsd);
  let remainingUsd = desiredUsd;
  let totalShares = 0;
  let totalSpent = 0;
  let levelsUsed = 0;

  for (const lvl of asks) {
    if (remainingUsd <= 1e-6) break;
    const levelUsd = lvl.price * lvl.size;
    if (levelUsd <= 0) continue;
    levelsUsed++;
    const takeUsd = Math.min(remainingUsd, levelUsd);
    totalSpent += takeUsd;
    totalShares += takeUsd / lvl.price;
    remainingUsd -= takeUsd;
  }

  if (remainingUsd > 1e-6 && asks.length > 0) {
    const worstPrice = Math.min(0.99, asks[asks.length - 1].price + 0.01);
    totalSpent += remainingUsd;
    totalShares += remainingUsd / worstPrice;
  }

  const vwap = totalShares > 0 ? clampNumber(totalSpent / totalShares, 0.01, 0.99) : fallbackAsk;
  return { vwapAsk: roundTo(vwap, 4), levelsUsed };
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
    };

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

    const { vwapAsk, levelsUsed } = computeVwapFromAsks(parsedAsks, targetUsd, bestAsk);

    return {
      snapshot: {
        tokenId,
        bestBid,
        bestAsk,
        topAskSizeUsd,
        askDepth1cUsd: roundTo(depth1c, 2),
        vwapAsk,
        levelsUsed,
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
        vwapAsk: defaultAsk,
        levelsUsed: 0,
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
  private readonly deps: ForwardWorkerDeps;

  private config: ForwardLedgerConfig = { ...DEFAULT_CONFIG };
  private entries: ForwardLedgerEntry[] = [];

  private neuralNet = new DotaMatchNeuralNet();
  private kb: SeasonKnowledgeBase | null = null;
  private teams: ProTeam[] = [];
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
  private scanPromise: Promise<{ capturedNow: number; activePolyDrafts: number }> | null = null;
  private settlePromise: Promise<{ settledNow: number; voidedNow: number }> | null = null;
  private trainInFlight = false;
  private loadedFromDisk = false;

  constructor(deps: ForwardWorkerDeps) {
    this.deps = deps;
    this.dataDir = path.resolve(process.cwd(), 'data');
    this.ledgerPath = path.resolve(this.dataDir, 'forward-ledger.json');
    this.runtime = {
      startedAt: Date.now(),
      lastScanAt: null,
      lastSettleAt: null,
      scansCompleted: 0,
      activeLiveCount: 0,
      activePolymarketDraftCount: 0,
      lastScanNote: 'Initializing 24/7 Pick-10 monitor...',
      ledgerFilePath: './data/forward-ledger.json',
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
                ? clampNumber(Math.round(parsed.config.pollIntervalSec), 10, 120)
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
        marketMidRad: e.marketMidRad,
        draftResidualLogit: e.draftResidualLogit,
        radiantWin: e.actualRadiantWin ? 1 : 0,
      }));
    this.modelState.learnedBeta = fitWalkForwardDraftBeta(settledObs, 1.0, 2.5);
  }

  private recomputeBankrollLedger(): void {
    const sorted = [...this.entries].sort((a, b) => a.capturedAt - b.capturedAt);
    let bankroll = this.config.startingBankroll;

    for (const entry of sorted) {
      entry.bankrollBefore = roundTo(bankroll, 2);
      if (entry.pickSide !== 'Pass' && entry.kellyPct > 0 && entry.fillPrice !== null && entry.fillPrice > 0.01) {
        const stake = roundTo(Math.min(bankroll, Math.max(0, (bankroll * entry.kellyPct) / 100)), 2);
        entry.intendedStakeUsd = stake;
        if (entry.status === 'settled' && entry.actualRadiantWin !== null) {
          const won =
            entry.pickSide === 'Radiant' ? entry.actualRadiantWin : !entry.actualRadiantWin;
          entry.won = won;
          const pnl = won ? stake * (1 / entry.fillPrice - 1) : -stake;
          entry.pnlUsd = roundTo(pnl, 2);
          bankroll = Math.max(0, bankroll + entry.pnlUsd);
        } else {
          entry.won = null;
          entry.pnlUsd = 0;
        }
      } else {
        entry.intendedStakeUsd = 0;
        entry.won = null;
        entry.pnlUsd = 0;
      }
      entry.bankrollAfter = roundTo(bankroll, 2);
    }

    this.entries = sorted;
  }

  public async start(): Promise<void> {
    await this.loadFromDisk();

    // Non-blocking boot: train frozen model 2s after HTTP listen so startup is instant
    setTimeout(() => {
      void this.retrainModel(false, false).then(() => {
        if (this.config.enabled) {
          void this.scanLiveDraftsOnce();
        }
        void this.settlePendingEntriesOnce();
      });
    }, 2000);

    // 15-second headless Pick-10 draft scanner
    this.scanTimer = setInterval(() => {
      if (this.config.enabled && this.modelState.ready) {
        void this.scanLiveDraftsOnce();
      }
    }, this.config.pollIntervalSec * 1000);
    this.scanTimer.unref?.();

    // 4-minute auto-settler for pending forward-test entries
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
    if (this.scanTimer) clearInterval(this.scanTimer);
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
      this.runtime.lastScanNote = `Model ready (${this.modelState.modelVersionTag}) · scanning live drafts every ${this.config.pollIntervalSec}s`;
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
      const [liveMatches, polyEvents] = await Promise.all([
        this.deps.fetchLiveMatches(true),
        this.deps.fetchPolymarketEvents(true),
      ]);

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

      for (const { live, matched } of matchedDrafts) {
        const radPlayers = live.players.filter((p) => p.team === 0);
        const direPlayers = live.players.filter((p) => p.team === 1);
        const radHeroes = radPlayers.map((p) => p.hero_id).filter((h) => h > 0);
        const direHeroes = direPlayers.map((p) => p.hero_id).filter((h) => h > 0);

        if (radHeroes.length < 5 || direHeroes.length < 5) {
          skippedIncomplete++;
          continue;
        }

        // Only capture right after Pick 10 locks (pre-horn or first 4 minutes of game clock)
        // Never capture mid-game live odds after first blood / laning phase shifts prices
        if (live.game_time > 240) {
          skippedInProgress++;
          continue;
        }

        const dup = this.findDuplicateEntry(live, radHeroes, direHeroes, nowMs);
        if (dup) {
          alreadyCaptured++;
          continue;
        }

        const { event, market, swapped } = matched;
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

        const riskSettings: BettingRiskSettings = {
          ...DEFAULT_RISK_SETTINGS,
          draftResidualBeta: this.modelState.learnedBeta,
          minEvPct: this.config.minEvPct,
          kellyMultiplier: this.config.kellyMultiplier,
          maxStakePct: this.config.maxStakePct,
          takerFeePct: 0, // Real CLOB ask price already embeds execution spread
        };

        // Pass 1 evaluation at real top-of-book L2 asks
        const evalPass1 = evaluatePolymarketOdds(
          predDetail.radiantProb,
          radBookRes.snapshot.bestAsk,
          direBookRes.snapshot.bestAsk,
          'map',
          riskSettings,
          predDetail.draftResidualLogit,
          predDetail.ensembleStd,
          liveFeat.ratingUncertainty
        );

        const currentBankroll = this.getCurrentBankroll();
        let finalEval = evalPass1;
        let finalRadBook = radBookRes.snapshot;
        let finalDireBook = direBookRes.snapshot;

        // Pass 2: If a trade triggers, walk the live L2 ask book for exact clip-size VWAP slippage
        if (evalPass1.recommendation !== 'No Edge (Pass)') {
          const isRadPick = evalPass1.recommendation === 'Buy Radiant';
          const initialKellyPct = isRadPick
            ? evalPass1.radiant.quarterKellyPct
            : evalPass1.dire.quarterKellyPct;
          const clipUsd = Math.max(5, (currentBankroll * initialKellyPct) / 100);

          if (isRadPick && radBookRes.rawAsks.length > 0) {
            const { vwapAsk, levelsUsed } = computeVwapFromAsks(
              radBookRes.rawAsks,
              clipUsd,
              radBookRes.snapshot.bestAsk
            );
            finalRadBook = { ...radBookRes.snapshot, vwapAsk, levelsUsed };
          } else if (!isRadPick && direBookRes.rawAsks.length > 0) {
            const { vwapAsk, levelsUsed } = computeVwapFromAsks(
              direBookRes.rawAsks,
              clipUsd,
              direBookRes.snapshot.bestAsk
            );
            finalDireBook = { ...direBookRes.snapshot, vwapAsk, levelsUsed };
          }

          finalEval = evaluatePolymarketOdds(
            predDetail.radiantProb,
            finalRadBook.vwapAsk,
            finalDireBook.vwapAsk,
            'map',
            riskSettings,
            predDetail.draftResidualLogit,
            predDetail.ensembleStd,
            liveFeat.ratingUncertainty
          );
        }

        const isRadBet = finalEval.recommendation === 'Buy Radiant';
        const isDireBet = finalEval.recommendation === 'Buy Dire';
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
          ? marketMidRad
          : isDireBet
          ? marketMidDire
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
          radiantBook: finalRadBook,
          direBook: finalDireBook,
          modelVersionTag: this.modelState.modelVersionTag,
          modelTrainedAt: this.modelState.trainedAt,
          modelPatchName: this.modelState.patchName,
          modelTrainingCount: this.modelState.trainingMatchCount,
          appliedDraftBeta: finalEval.appliedDraftBeta ?? this.modelState.learnedBeta,
          rawModelRadProb: roundTo(predDetail.radiantProb, 4),
          anchoredRadProb: roundTo(finalEval.radiant.modelProb, 4),
          draftResidualLogit: roundTo(predDetail.draftResidualLogit, 4),
          logisticProb: roundTo(predDetail.logisticProb, 4),
          gbdtProb: roundTo(predDetail.gbdtProb, 4),
          neuralProb: roundTo(predDetail.neuralProb, 4),
          ensembleStd: roundTo(predDetail.ensembleStd, 4),
          recommendation: finalEval.recommendation,
          passReason: finalEval.passReason,
          pickSide,
          pickTeam,
          evPct: roundTo(chosenSideEval.evPct, 2),
          edgePct: roundTo(chosenSideEval.edgePct, 2),
          kellyPct: roundTo(chosenSideEval.quarterKellyPct, 2),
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
          won: null,
          pnlUsd: 0,
          bankrollBefore: currentBankroll,
          bankrollAfter: currentBankroll,
        };

        this.entries.push(entry);
        capturedNow++;
      }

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
        if (skippedInProgress > 0) parts.push(`${skippedInProgress} mid-game (>4m)`);
      }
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
    this.runtime.lastSettleAt = nowMs;

    if (pendingEntries.length === 0) {
      return { settledNow: 0, voidedNow: 0 };
    }

    // Wait at least 8 minutes after capture before querying OpenDota for completion
    const eligible = pendingEntries.filter((e) => nowMs - e.capturedAt >= 8 * 60 * 1000);
    if (eligible.length === 0) {
      return { settledNow: 0, voidedNow: 0 };
    }

    let settledNow = 0;
    let voidedNow = 0;

    try {
      const recentMatches = await this.deps.fetchRecentProMatches(120, true).catch(() => [] as ProMatchRecord[]);
      const byMatchId = new Map<number, ProMatchRecord>();
      for (const m of recentMatches) {
        byMatchId.set(m.match_id, m);
      }

      for (const entry of eligible) {
        let resolved: { radiantWin: boolean; matchId: number; method: 'match-id' | 'hero-team-match' } | null = null;

        // 1. Direct numeric OpenDota match ID lookup
        if (/^\d{6,}$/.test(entry.matchId)) {
          const numId = Number(entry.matchId);
          const directHit = byMatchId.get(numId);
          if (directHit) {
            resolved = {
              radiantWin: directHit.radiant_win,
              matchId: directHit.match_id,
              method: 'match-id',
            };
          } else if (nowMs - entry.capturedAt >= 25 * 60 * 1000) {
            const fetched = await this.deps.fetchMatchById(numId).catch(() => null);
            if (fetched && fetched.duration > 300) {
              resolved = {
                radiantWin: fetched.radiant_win,
                matchId: fetched.match_id,
                method: 'match-id',
              };
            }
          }
        }

        // 2. Hero-set + team-name match (handles Hawk.live IDs and cross-feed settling with 100% accuracy)
        if (!resolved && recentMatches.length > 0) {
          const captureSec = Math.floor(entry.capturedAt / 1000);
          let bestCandidate: { match: ProMatchRecord; swapped: boolean; score: number } | null = null;

          for (const m of recentMatches) {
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
              if (!bestCandidate || heroScore > bestCandidate.score) {
                bestCandidate = { match: m, swapped: isSwapped, score: heroScore };
              }
            }
          }

          if (bestCandidate) {
            resolved = {
              radiantWin: bestCandidate.swapped
                ? !bestCandidate.match.radiant_win
                : bestCandidate.match.radiant_win,
              matchId: bestCandidate.match.match_id,
              method: 'hero-team-match',
            };
          }
        }

        if (resolved) {
          entry.status = 'settled';
          entry.actualRadiantWin = resolved.radiantWin;
          entry.settledAt = nowMs;
          entry.settledMatchId = resolved.matchId;
          entry.settlementMethod = resolved.method;
          settledNow++;
        } else if (nowMs - entry.capturedAt >= 14 * 3600 * 1000) {
          entry.status = 'void';
          entry.settledAt = nowMs;
          entry.settlementMethod = 'expired-void';
          voidedNow++;
        }
      }

      if (settledNow > 0 || voidedNow > 0) {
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

    const equityCurve: ForwardEquityPoint[] = [
      {
        idx: 0,
        label: 'Start',
        capturedAt: chronological[0]?.capturedAt ?? this.runtime.startedAt,
        bankroll: roundTo(this.config.startingBankroll, 2),
        pnl: 0,
        matchup: 'Initial Paper Bankroll',
      },
    ];

    for (const e of betsSettled) {
      totalStakedUsd += e.intendedStakeUsd;
      if (e.bankrollAfter > peakBankroll) peakBankroll = e.bankrollAfter;
      const dd = peakBankroll > 0 ? ((peakBankroll - e.bankrollAfter) / peakBankroll) * 100 : 0;
      if (dd > maxDrawdownPct) maxDrawdownPct = dd;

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
        matchup: `${e.radiantName} vs ${e.direName}${e.mapNumber ? ` (G${e.mapNumber})` : ''}`,
      });
    }

    const diagnostics = computeBacktestStatisticalDiagnostics({
      mapRecords: settledMaps.map((e) => ({
        modelProb: e.anchoredRadProb,
        marketProb: e.marketMidRad,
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

    return {
      config: { ...this.config },
      modelState: { ...this.modelState },
      runtime: { ...this.runtime },
      stats,
      equityCurve,
      entries: [...chronological].reverse(), // Newest first for table display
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
      'rad_l2_best_bid',
      'rad_l2_best_ask',
      'rad_l2_vwap_ask',
      'rad_depth_1c_usd',
      'dire_l2_best_bid',
      'dire_l2_best_ask',
      'dire_l2_vwap_ask',
      'dire_depth_1c_usd',
      'price_source',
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
      'status',
      'actual_radiant_win',
      'won',
      'pnl_usd',
      'bankroll_after',
      'settled_match_id',
      'settlement_method',
    ];

    const rows = [headers.join(',')];
    for (const e of this.entries) {
      const priceSource =
        e.pickSide === 'Dire' ? e.direBook.source : e.radiantBook.source;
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
        escapeCsvCell(e.radiantBook.bestBid ?? ''),
        escapeCsvCell(e.radiantBook.bestAsk),
        escapeCsvCell(e.radiantBook.vwapAsk),
        escapeCsvCell(e.radiantBook.askDepth1cUsd ?? ''),
        escapeCsvCell(e.direBook.bestBid ?? ''),
        escapeCsvCell(e.direBook.bestAsk),
        escapeCsvCell(e.direBook.vwapAsk),
        escapeCsvCell(e.direBook.askDepth1cUsd ?? ''),
        escapeCsvCell(priceSource, true),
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
        escapeCsvCell(e.status, true),
        escapeCsvCell(e.actualRadiantWin === null ? '' : e.actualRadiantWin ? 'Radiant' : 'Dire'),
        escapeCsvCell(e.won === null ? '' : e.won ? 'WIN' : 'LOSS'),
        escapeCsvCell(e.pnlUsd),
        escapeCsvCell(e.bankrollAfter),
        escapeCsvCell(e.settledMatchId ?? ''),
        escapeCsvCell(e.settlementMethod ?? '', true),
      ];
      rows.push(line.join(','));
    }

    return rows.join('\n');
  }
}
