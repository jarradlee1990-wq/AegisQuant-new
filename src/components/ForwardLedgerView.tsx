import {
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Lock,
  Pause,
  Play,
  RefreshCw,
  Search,
  Server,
  Unlock,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  fetchForwardLedger,
  getStoredAdminToken,
  setStoredAdminToken,
  triggerForwardRetrain,
  triggerForwardScan,
  triggerForwardSettle,
  updateForwardConfig,
} from '../services/openDotaClient';
import type { ForwardLedgerEntry, ForwardLedgerResponse } from '../types/dota';

type FilterMode = 'all' | 'bets' | 'pending' | 'settled' | 'passed';

interface ForwardLedgerViewProps {
  initialLedger?: ForwardLedgerResponse | null;
  onLedgerUpdated?: (ledger: ForwardLedgerResponse) => void;
  onInspectEntry?: (entry: ForwardLedgerEntry) => void;
}

const AWS_RUNBOOK_SNIPPET = `# 1. Launch Ubuntu 24.04 EC2 (t3.small) in AWS eu-west-2 (London)
#    Security Group: allow SSH (22) from YOUR IP only; restrict TCP 3000 to YOUR IP
#    (or tunnel locally with: ssh -L 3000:127.0.0.1:3000 ubuntu@<EC2_IP>)

# 2. Install Node.js 22 + PM2
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt-get install -y nodejs git
sudo npm install -g pm2

# 3. Clone project, install dependencies, and build frontend bundle
npm install --legacy-peer-deps
npm run build

# 4. Protect control endpoints with a strong ADMIN_TOKEN (+ optional OpenDota key)
echo "ADMIN_TOKEN=$(openssl rand -hex 24)" >> .env
# echo "OPENDOTA_API_KEY=your_key" >> .env

# 5. Start 24/7 server + headless Pick-10 worker & survive reboots
NODE_ENV=production PORT=3000 pm2 start npm --name aegis-quant -- start
pm2 save
pm2 startup

# Persistent ledger & OpenDota disk cache stored atomically at:
# ./data/forward-ledger.json  and  ./data/opendota-cache.json`;

function formatTimestamp(ms: number | null): string {
  if (!ms) return '—';
  return new Date(ms).toLocaleString('en-US', {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  });
}

function formatGameClock(sec: number): string {
  if (sec <= 0) return 'Pre-horn';
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

function formatUsd(val: number, signed = false): string {
  const abs = Math.abs(val).toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (signed) {
    if (val > 0) return `+$${abs}`;
    if (val < 0) return `-$${abs}`;
    return `$${abs}`;
  }
  return val < 0 ? `-$${abs}` : `$${abs}`;
}

function formatCents(prob: number | null): string {
  if (prob === null || !Number.isFinite(prob)) return '—';
  return `${(prob * 100).toFixed(1)}¢`;
}

function formatBookSourceLabel(source: 'clob-l2' | 'gamma-bbo' | 'mid-fallback'): string {
  if (source === 'clob-l2') return 'L2 Book';
  if (source === 'gamma-bbo') return 'Gamma BBO';
  return 'Mid +1¢';
}

export function ForwardLedgerView({
  initialLedger = null,
  onLedgerUpdated,
  onInspectEntry,
}: ForwardLedgerViewProps) {
  const [ledger, setLedger] = useState<ForwardLedgerResponse | null>(initialLedger);
  const [loading, setLoading] = useState(!initialLedger);
  const [error, setError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const [scanning, setScanning] = useState(false);
  const [settling, setSettling] = useState(false);
  const [retraining, setRetraining] = useState(false);
  const [savingConfig, setSavingConfig] = useState(false);

  const [filterMode, setFilterMode] = useState<FilterMode>('all');
  const [searchQuery, setSearchQuery] = useState('');

  const [bankrollInput, setBankrollInput] = useState(
    initialLedger ? String(initialLedger.config.startingBankroll) : '1000'
  );
  const [minEvInput, setMinEvInput] = useState(
    initialLedger ? String(initialLedger.config.minEvPct) : '4.0'
  );
  const [showAwsGuide, setShowAwsGuide] = useState(false);
  const [copiedAws, setCopiedAws] = useState(false);
  const [chartMode, setChartMode] = useState<'pnl' | 'bankroll'>('pnl');
  const [adminTokenInput, setAdminTokenInput] = useState(() => getStoredAdminToken());

  const applyLedgerUpdate = useCallback(
    (data: ForwardLedgerResponse, syncInputs = false) => {
      setLedger(data);
      if (syncInputs) {
        setBankrollInput(String(data.config.startingBankroll));
        setMinEvInput(String(data.config.minEvPct));
      }
      onLedgerUpdated?.(data);
    },
    [onLedgerUpdated]
  );

  const loadLedger = useCallback(
    async (silent = false) => {
      if (!silent) setLoading(true);
      try {
        const data = await fetchForwardLedger();
        applyLedgerUpdate(data, !silent);
        setError(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Unable to fetch forward-test ledger.');
      } finally {
        if (!silent) setLoading(false);
      }
    },
    [applyLedgerUpdate]
  );

  const hasInitialLedgerRef = useRef(Boolean(initialLedger));

  useEffect(() => {
    void loadLedger(hasInitialLedgerRef.current);
    const interval = setInterval(() => {
      if (document.visibilityState === 'visible') {
        void loadLedger(true);
      }
    }, 30000);
    return () => clearInterval(interval);
  }, [loadLedger]);

  const handleScanNow = async () => {
    if (scanning) return;
    setScanning(true);
    setError(null);
    try {
      const res = await triggerForwardScan();
      applyLedgerUpdate(res.ledger);
      setStatusMessage(
        res.capturedNow > 0
          ? `Captured ${res.capturedNow} new Pick-10 map${res.capturedNow === 1 ? '' : 's'} with live L2 orderbook pricing.`
          : `Scan complete: ${res.activePolyDrafts} active Polymarket live map${res.activePolyDrafts === 1 ? '' : 's'} checked, 0 new Pick-10 locks.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Live scan failed.');
    } finally {
      setScanning(false);
    }
  };

  const handleSettleNow = async () => {
    if (settling) return;
    setSettling(true);
    setError(null);
    try {
      const res = await triggerForwardSettle();
      applyLedgerUpdate(res.ledger);
      setStatusMessage(
        res.settledNow > 0 || res.voidedNow > 0
          ? `Settled ${res.settledNow} map${res.settledNow === 1 ? '' : 's'} via Polymarket/OpenDota${res.voidedNow > 0 ? `, voided ${res.voidedNow}` : ''}.`
          : 'Settlement check complete: no pending markets have resolved on Polymarket yet.'
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Settlement check failed.');
    } finally {
      setSettling(false);
    }
  };

  const handleRetrainModel = async () => {
    if (retraining) return;
    setRetraining(true);
    setError(null);
    try {
      const res = await triggerForwardRetrain(true, true);
      applyLedgerUpdate(res.ledger);
      setStatusMessage(
        `Refit headless ensemble (${res.ledger.modelState.modelVersionTag}) on ${res.ledger.modelState.trainingMatchCount} OpenDota matches.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Model refit failed.');
    } finally {
      setRetraining(false);
    }
  };

  const handleToggleEnabled = async () => {
    if (!ledger || savingConfig) return;
    setSavingConfig(true);
    try {
      const res = await updateForwardConfig({ enabled: !ledger.config.enabled });
      applyLedgerUpdate(res.ledger);
      setStatusMessage(
        res.ledger.config.enabled
          ? '24/7 background Pick-10 capture resumed.'
          : '24/7 background Pick-10 capture paused.'
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to update capture status.');
    } finally {
      setSavingConfig(false);
    }
  };

  const handleToggleFreezeModel = async () => {
    if (!ledger || savingConfig) return;
    setSavingConfig(true);
    try {
      const res = await updateForwardConfig({ freezeModel: !ledger.config.freezeModel });
      applyLedgerUpdate(res.ledger);
      setStatusMessage(
        res.ledger.config.freezeModel
          ? `Model weights frozen at ${res.ledger.modelState.modelVersionTag} for strict untouched out-of-sample logging.`
          : `Automatic 6-hour rolling model refresh enabled.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to update model freeze setting.');
    } finally {
      setSavingConfig(false);
    }
  };

  const handleApplyParams = async () => {
    if (savingConfig) return;
    const bankroll = Number(bankrollInput);
    const minEv = Number(minEvInput);
    if (!Number.isFinite(bankroll) || bankroll < 10 || bankroll > 1_000_000) {
      setError('Starting bankroll must be between $10 and $1,000,000.');
      return;
    }
    if (!Number.isFinite(minEv) || minEv < 0 || minEv > 25) {
      setError('Minimum EV threshold must be between 0% and 25%.');
      return;
    }
    setSavingConfig(true);
    setError(null);
    try {
      const res = await updateForwardConfig({
        startingBankroll: bankroll,
        minEvPct: minEv,
      });
      applyLedgerUpdate(res.ledger, true);
      setStatusMessage('Updated paper bankroll and minimum EV threshold.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to save parameters.');
    } finally {
      setSavingConfig(false);
    }
  };

  const handleCopyAws = async () => {
    try {
      await navigator.clipboard.writeText(AWS_RUNBOOK_SNIPPET);
      setCopiedAws(true);
      setTimeout(() => setCopiedAws(false), 2000);
    } catch {
      // ignore clipboard denial
    }
  };

  const filteredEntries = useMemo(() => {
    if (!ledger) return [];
    const q = searchQuery.trim().toLowerCase();
    return ledger.entries.filter((e) => {
      if (filterMode === 'bets' && e.pickSide === 'Pass') return false;
      if (filterMode === 'pending' && e.status !== 'pending') return false;
      if (filterMode === 'settled' && e.status !== 'settled') return false;
      if (filterMode === 'passed' && e.pickSide !== 'Pass') return false;
      if (q) {
        const hay = `${e.radiantName} ${e.direName} ${e.leagueName} ${e.polymarketMarketLabel} ${e.matchId}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [ledger, filterMode, searchQuery]);

  if (loading && !ledger) {
    return (
      <div className="space-y-6">
        <div className="bg-[#111827] border border-slate-800 rounded-lg p-6 space-y-4">
          <div className="h-6 w-64 bg-slate-800/70 rounded animate-pulse" />
          <div className="h-4 w-96 bg-slate-800/50 rounded animate-pulse" />
          <div className="grid grid-cols-2 lg:grid-cols-6 gap-4 pt-2">
            {Array.from({ length: 6 }).map((_, i) => (
              <div key={i} className="h-20 bg-slate-800/40 rounded animate-pulse" />
            ))}
          </div>
        </div>
        <div className="h-72 bg-[#111827] border border-slate-800 rounded-lg animate-pulse" />
      </div>
    );
  }

  const stats = ledger?.stats;
  const config = ledger?.config;
  const modelState = ledger?.modelState;
  const runtime = ledger?.runtime;

  const formatDraftHeroes = (ids: number[]) =>
    ids
      .map((id) => ledger?.heroNames?.[id] ?? `#${id}`)
      .join(', ');

  return (
    <div className="space-y-6">
      {/* Error / Action Feedback Banner */}
      {error && (
        <div className="p-4 bg-red-950/40 border border-red-900/60 rounded-lg flex items-center justify-between gap-4 text-sm text-red-200">
          <span>{error}</span>
          <button
            type="button"
            onClick={() => setError(null)}
            className="text-xs font-medium text-red-300 hover:text-red-100 whitespace-nowrap shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {statusMessage && !error && (
        <div className="px-4 py-3 bg-[#111827] border border-slate-800 rounded-lg flex items-center justify-between gap-4 text-xs text-slate-300">
          <span>{statusMessage}</span>
          <button
            type="button"
            onClick={() => setStatusMessage(null)}
            className="text-slate-500 hover:text-slate-200 whitespace-nowrap shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Primary Control Surface */}
      <section className="bg-[#111827] border border-slate-800 rounded-lg">
        <div className="p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-slate-800">
          <div className="space-y-1.5 min-w-0">
            <h1 className="text-xl font-semibold tracking-tight text-slate-100 text-balance">
              Live Forward-Test Ledger
            </h1>
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-slate-400">
              <span
                className={
                  config?.enabled ? 'text-emerald-400 font-medium' : 'text-amber-400 font-medium'
                }
              >
                {config?.enabled
                  ? `Recorder Active (${runtime?.draftPollIntervalSec ?? config.pollIntervalSec}s draft / ${runtime?.idlePollIntervalSec ?? 15}s idle)`
                  : 'Recorder Paused'}
              </span>
              <span aria-hidden="true">·</span>
              <span className="font-mono tabular-nums text-slate-300">
                {modelState?.training
                  ? 'Training headless ensemble...'
                  : modelState?.ready
                  ? `${modelState.modelVersionTag} (Patch ${modelState.patchName} · β=${modelState.learnedBeta.toFixed(2)})`
                  : 'Initializing model...'}
              </span>
              <span aria-hidden="true">·</span>
              <span className="font-mono tabular-nums">
                Last scan {formatTimestamp(runtime?.lastScanAt ?? null)}
              </span>
              {runtime?.openDotaRateLimited ? (
                <>
                  <span aria-hidden="true">·</span>
                  <span className="text-emerald-400 font-mono">
                    Backup Stats Active (Hawk.live + Seed Cache)
                  </span>
                </>
              ) : runtime?.openDotaRemainingDay !== null &&
                runtime?.openDotaRemainingDay !== undefined ? (
                <>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums text-slate-500">
                    OpenDota {runtime.openDotaRemainingDay}/day left + Hawk.live
                  </span>
                </>
              ) : null}
            </div>
            {runtime?.lastScanNote && (
              <p className="text-xs text-slate-400">{runtime.lastScanNote}</p>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              disabled={scanning || !modelState?.ready}
              onClick={handleScanNow}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-slate-950 bg-amber-500 hover:bg-amber-400 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${scanning ? 'animate-spin' : ''}`} />
              <span>{scanning ? 'Scanning...' : 'Scan Live Drafts'}</span>
            </button>
            <button
              type="button"
              disabled={settling}
              onClick={handleSettleNow}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <span>{settling ? 'Settling...' : 'Settle Pending'}</span>
            </button>
            <button
              type="button"
              disabled={retraining || modelState?.training}
              onClick={handleRetrainModel}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <span>{retraining || modelState?.training ? 'Refitting...' : 'Refit Model'}</span>
            </button>
            <a
              href="/api/forward-ledger/export.csv"
              download
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export CSV</span>
            </a>
            <a
              href="/api/price-path/export.csv"
              download
              title="Download append-only price-path snapshots (pre-draft, picks 1-10, +0/+30/+60/+120/+300s)"
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              <span>
                Price Path CSV
                {typeof runtime?.pricePathCount === 'number' && runtime.pricePathCount > 0
                  ? ` (${runtime.pricePathCount})`
                  : ''}
              </span>
            </a>
          </div>
        </div>

        {/* Settings & OOS Governance Strip */}
        <div className="px-5 py-3.5 flex flex-wrap items-center justify-between gap-4 text-xs bg-[#0E1420]/60 rounded-b-lg">
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={savingConfig}
              onClick={handleToggleEnabled}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md font-medium border transition-colors whitespace-nowrap shrink-0 ${
                config?.enabled
                  ? 'border-emerald-800/80 bg-emerald-950/40 text-emerald-300 hover:bg-emerald-950/70'
                  : 'border-slate-700 bg-slate-800/70 text-slate-300 hover:bg-slate-800'
              }`}
            >
              {config?.enabled ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{config?.enabled ? 'Auto-Capture On' : 'Auto-Capture Off'}</span>
            </button>

            <button
              type="button"
              disabled={savingConfig}
              onClick={handleToggleFreezeModel}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md font-medium border transition-colors whitespace-nowrap shrink-0 ${
                config?.freezeModel
                  ? 'border-amber-700/80 bg-amber-950/40 text-amber-300 hover:bg-amber-950/70'
                  : 'border-slate-700 bg-slate-800/70 text-slate-300 hover:bg-slate-800'
              }`}
              title="Freeze model weights so future live captures are evaluated on one fixed untouched checkpoint"
            >
              {config?.freezeModel ? (
                <Lock className="w-3.5 h-3.5" />
              ) : (
                <Unlock className="w-3.5 h-3.5" />
              )}
              <span>{config?.freezeModel ? 'Weights Frozen (Strict OOS)' : 'Auto-Refit Every 6h'}</span>
            </button>

            <span className="text-slate-500 hidden sm:inline">
              Disk:{' '}
              <span className="font-mono text-slate-300">{runtime?.ledgerFilePath}</span>
              {' · '}
              <span className="font-mono text-slate-300">
                {runtime?.pricePathFilePath ?? './data/price-path.jsonl'}
              </span>
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <label className="flex items-center gap-1.5 text-slate-400">
              <span>Paper Bankroll ($)</span>
              <input
                type="number"
                min={10}
                max={1000000}
                step={50}
                value={bankrollInput}
                onChange={(e) => setBankrollInput(e.target.value)}
                className="w-24 px-2.5 py-1 bg-[#0B0F17] border border-slate-700 rounded text-slate-100 font-mono tabular-nums text-xs focus:outline-none focus:border-amber-500"
              />
            </label>
            <label className="flex items-center gap-1.5 text-slate-400">
              <span>Min EV (%)</span>
              <input
                type="number"
                min={0}
                max={25}
                step={0.5}
                value={minEvInput}
                onChange={(e) => setMinEvInput(e.target.value)}
                className="w-16 px-2.5 py-1 bg-[#0B0F17] border border-slate-700 rounded text-slate-100 font-mono tabular-nums text-xs focus:outline-none focus:border-amber-500"
              />
            </label>
            <button
              type="button"
              disabled={savingConfig}
              onClick={handleApplyParams}
              className="px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              Apply
            </button>
            {runtime?.adminProtected && (
              <label className="flex items-center gap-1.5 text-slate-400 border-l border-slate-800 pl-3">
                <Lock className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                <input
                  type="password"
                  placeholder="Admin token"
                  value={adminTokenInput}
                  onChange={(e) => {
                    setAdminTokenInput(e.target.value);
                    setStoredAdminToken(e.target.value);
                  }}
                  className="w-28 px-2 py-1 bg-[#0B0F17] border border-slate-700 rounded text-slate-100 font-mono text-xs focus:outline-none focus:border-amber-500"
                />
              </label>
            )}
          </div>
        </div>
      </section>

      {/* 6-Column Forward-Test KPI Strip (Flat Hairline Grid) */}
      {stats && (
        <section className="bg-[#111827] border border-slate-800 rounded-lg grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 divide-y md:divide-y-0 md:divide-x divide-slate-800">
          <div className="p-4 space-y-1">
            <div className="text-xs text-slate-400">Paper Bankroll</div>
            <div className="text-xl font-semibold font-mono tabular-nums text-slate-100">
              {formatUsd(stats.currentBankroll)}
            </div>
            <div
              className={`text-xs font-mono tabular-nums ${
                stats.netPnlUsd > 0
                  ? 'text-emerald-400'
                  : stats.netPnlUsd < 0
                  ? 'text-red-400'
                  : 'text-slate-400'
              }`}
            >
              {formatUsd(stats.netPnlUsd, true)} ({stats.netReturnPct >= 0 ? '+' : ''}
              {stats.netReturnPct.toFixed(1)}%)
            </div>
          </div>

          <div className="p-4 space-y-1">
            <div className="text-xs text-slate-400">Settled Trades</div>
            <div className="text-xl font-semibold font-mono tabular-nums text-slate-100">
              {stats.betsWon}–{stats.betsLost}
            </div>
            <div className="text-xs text-slate-400 font-mono tabular-nums">
              {stats.betsSettled > 0 ? `${stats.winRatePct.toFixed(1)}% win` : '0 settled'} ·{' '}
              {stats.betsPending} open
            </div>
          </div>

          <div className="p-4 space-y-1">
            <div className="text-xs text-slate-400">Realized ROI vs EV</div>
            <div
              className={`text-xl font-semibold font-mono tabular-nums ${
                stats.realizedRoiPct > 0
                  ? 'text-emerald-400'
                  : stats.realizedRoiPct < 0
                  ? 'text-red-400'
                  : 'text-slate-200'
              }`}
            >
              {stats.betsSettled > 0
                ? `${stats.realizedRoiPct >= 0 ? '+' : ''}${stats.realizedRoiPct.toFixed(1)}%`
                : '—'}
            </div>
            <div className="text-xs text-slate-400 font-mono tabular-nums">
              Exp EV {stats.betsSettled > 0 ? `+${stats.expectedEvPct.toFixed(1)}%` : '—'} · Sharpe{' '}
              {stats.betsSettled >= 2 ? stats.sharpeRatio.toFixed(2) : '—'}
            </div>
          </div>

          <div className="p-4 space-y-1">
            <div className="text-xs text-slate-400">Live Brier vs Market</div>
            <div
              className={`text-xl font-semibold font-mono tabular-nums ${
                stats.settledMapsCount === 0
                  ? 'text-slate-200'
                  : stats.brierSkillScore > 0
                  ? 'text-emerald-400'
                  : 'text-red-400'
              }`}
            >
              {stats.settledMapsCount > 0
                ? `${stats.brierSkillScore >= 0 ? '+' : ''}${(stats.brierSkillScore * 100).toFixed(2)}%`
                : '—'}
            </div>
            <div className="text-xs text-slate-400 font-mono tabular-nums">
              {stats.settledMapsCount > 0
                ? `p=${stats.brierPValue.toFixed(3)} · N=${stats.settledMapsCount}`
                : 'Needs settled maps'}
            </div>
          </div>

          <div className="p-4 space-y-1">
            <div className="text-xs text-slate-400">Live L2 Book Execution</div>
            <div className="text-xl font-semibold font-mono tabular-nums text-slate-100">
              {stats.avgSlippageCents !== null
                ? `${stats.avgSlippageCents >= 0 ? '+' : ''}${stats.avgSlippageCents.toFixed(2)}¢`
                : '—'}
            </div>
            <div className="text-xs text-slate-400 font-mono tabular-nums">
              Depth {stats.avgAskDepth1cUsd !== null ? formatUsd(stats.avgAskDepth1cUsd) : '—'} ·{' '}
              {stats.l2CaptureRatePct.toFixed(0)}% L2
            </div>
          </div>

          <div className="p-4 space-y-1">
            <div className="text-xs text-slate-400">Pick-10 Captures</div>
            <div className="text-xl font-semibold font-mono tabular-nums text-slate-100">
              {stats.totalCaptured}
            </div>
            <div className="text-xs text-slate-400 font-mono tabular-nums">
              {stats.pendingCount} pending · Max DD {stats.maxDrawdownPct.toFixed(1)}%
            </div>
          </div>
        </section>
      )}

      {/* Always-Visible Forward Paper PnL & $1,000 Bankroll Chart */}
      {ledger && (() => {
        const startBankroll = ledger.config.startingBankroll;
        const settledBetCount = ledger.stats.betsSettled;
        const pendingBets = ledger.entries.filter(
          (e) => e.pickSide !== 'Pass' && e.status === 'pending'
        );
        const pendingStakeUsd = pendingBets.reduce((acc, e) => acc + e.intendedStakeUsd, 0);
        const pendingEvUsd = pendingBets.reduce(
          (acc, e) => acc + e.intendedStakeUsd * (e.evPct / 100),
          0
        );

        const chartData =
          ledger.equityCurve.length > 1
            ? ledger.equityCurve
            : [
                ledger.equityCurve[0] ?? {
                  idx: 0,
                  label: 'Start',
                  capturedAt: ledger.runtime.startedAt,
                  bankroll: startBankroll,
                  pnl: 0,
                  cumulativePnl: 0,
                  expectedPnl: 0,
                  expectedBankroll: startBankroll,
                  stakeUsd: 0,
                  pickTeam: 'Initial Bankroll',
                  fillPrice: null,
                  evPct: 0,
                  won: null,
                  matchup: `Starting Bankroll ($${Math.round(startBankroll).toLocaleString('en-US')})`,
                },
                {
                  idx: 1,
                  label: 'Now',
                  capturedAt: Date.now(),
                  bankroll: startBankroll,
                  pnl: 0,
                  cumulativePnl: 0,
                  expectedPnl: 0,
                  expectedBankroll: startBankroll,
                  stakeUsd: 0,
                  pickTeam: 'Awaiting Settlement',
                  fillPrice: null,
                  evPct: 0,
                  won: null,
                  matchup:
                    pendingBets.length > 0
                      ? `${pendingBets.length} open bet${pendingBets.length === 1 ? '' : 's'} (${formatUsd(pendingStakeUsd)} staked)`
                      : 'Awaiting first settled taken bet',
                },
              ];

        const isPositive = ledger.stats.netPnlUsd >= 0;
        const strokeColor = isPositive ? '#10b981' : '#f43f5e';
        const realizedKey = chartMode === 'pnl' ? 'cumulativePnl' : 'bankroll';
        const expectedKey = chartMode === 'pnl' ? 'expectedPnl' : 'expectedBankroll';
        const baselineVal = chartMode === 'pnl' ? 0 : startBankroll;
        const lastExpectedPnl = chartData[chartData.length - 1]?.expectedPnl ?? 0;

        // Compute clean symmetric Y-axis bounds when flat at $0 / $1,000 so baseline is centered cleanly
        const yDomain: [number | 'auto', number | 'auto'] =
          settledBetCount === 0
            ? chartMode === 'pnl'
              ? [-100, 100]
              : [Math.max(0, startBankroll - 100), startBankroll + 100]
            : ['auto', 'auto'];

        return (
          <section className="bg-[#111827] border border-slate-800 rounded-lg p-5">
            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3 mb-4">
              <div>
                <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                  <h2 className="text-sm font-semibold text-slate-100">
                    Paper PnL Curve ({formatUsd(startBankroll)} Starting Bankroll)
                  </h2>
                  <span
                    className={`text-xs font-mono tabular-nums font-semibold ${
                      ledger.stats.netPnlUsd > 0
                        ? 'text-emerald-400'
                        : ledger.stats.netPnlUsd < 0
                        ? 'text-rose-400'
                        : 'text-slate-400'
                    }`}
                  >
                    {formatUsd(ledger.stats.netPnlUsd, true)} ({ledger.stats.netReturnPct >= 0 ? '+' : ''}
                    {ledger.stats.netReturnPct.toFixed(1)}%)
                  </span>
                </div>
                <p className="text-xs text-slate-400 mt-0.5">
                  Compounding paper PnL across Pick-10 bets (EV ≥ {ledger.config.minEvPct.toFixed(1)}%,{' '}
                  {ledger.config.kellyMultiplier}x Kelly, max {ledger.config.maxStakePct}% stake) net of live Polymarket CLOB spread &amp; 5%·p(1-p) taker fees
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3 shrink-0">
                <div className="flex items-center gap-3 text-[11px] font-mono tabular-nums text-slate-400">
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className="w-2.5 h-0.5 inline-block"
                      style={{ backgroundColor: strokeColor }}
                    />
                    <span>Realized</span>
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-0.5 inline-block bg-amber-400" />
                    <span>Expected EV ({formatUsd(lastExpectedPnl, true)})</span>
                  </span>
                </div>

                <div className="inline-flex p-0.5 bg-[#0B0F17] border border-slate-800 rounded-md text-[11px]">
                  <button
                    type="button"
                    onClick={() => setChartMode('pnl')}
                    className={`px-2.5 py-1 rounded font-medium transition-colors ${
                      chartMode === 'pnl'
                        ? 'bg-slate-800 text-amber-400'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Cumulative PnL ($)
                  </button>
                  <button
                    type="button"
                    onClick={() => setChartMode('bankroll')}
                    className={`px-2.5 py-1 rounded font-medium transition-colors ${
                      chartMode === 'bankroll'
                        ? 'bg-slate-800 text-amber-400'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Bankroll ($)
                  </button>
                </div>
              </div>
            </div>

            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={chartData} margin={{ top: 10, right: 12, left: 4, bottom: 0 }}>
                  <defs>
                    <linearGradient id="forwardPnlFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor={strokeColor} stopOpacity={0.28} />
                      <stop offset="95%" stopColor={strokeColor} stopOpacity={0.02} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
                  <XAxis
                    dataKey="label"
                    tick={{ fill: '#94a3b8', fontSize: 11 }}
                    axisLine={{ stroke: '#334155' }}
                    tickLine={false}
                  />
                  <YAxis
                    tick={{ fill: '#94a3b8', fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                    domain={yDomain}
                    tickFormatter={(v: number) =>
                      chartMode === 'pnl'
                        ? `${v > 0 ? '+' : v < 0 ? '-' : ''}$${Math.abs(Math.round(v))}`
                        : `$${Math.round(v)}`
                    }
                    width={62}
                  />
                  <Tooltip
                    content={({ active, payload }) => {
                      if (!active || !payload?.length) return null;
                      const pt = payload[0]?.payload as (typeof chartData)[number] | undefined;
                      if (!pt) return null;
                      return (
                        <div className="bg-[#0B0F17] border border-slate-700 rounded-md px-3 py-2 text-xs shadow-lg space-y-1">
                          <div className="font-semibold text-slate-100">{pt.matchup}</div>
                          <div className="text-[11px] font-mono tabular-nums text-slate-400">
                            {pt.label}
                            {pt.stakeUsd > 0 && (
                              <>
                                {' · '}Buy {pt.pickTeam}
                                {pt.fillPrice !== null ? ` @ ${formatCents(pt.fillPrice)}` : ''}
                              </>
                            )}
                          </div>
                          <div className="pt-1 border-t border-slate-800 grid grid-cols-2 gap-x-4 gap-y-0.5 font-mono tabular-nums">
                            <span className="text-slate-400">Cumulative PnL</span>
                            <span
                              className={`text-right font-semibold ${
                                pt.cumulativePnl > 0
                                  ? 'text-emerald-400'
                                  : pt.cumulativePnl < 0
                                  ? 'text-rose-400'
                                  : 'text-slate-200'
                              }`}
                            >
                              {formatUsd(pt.cumulativePnl, true)}
                            </span>
                            <span className="text-slate-400">Paper Bankroll</span>
                            <span className="text-right text-slate-100">
                              {formatUsd(pt.bankroll)}
                            </span>
                            <span className="text-slate-400">Expected EV PnL</span>
                            <span className="text-right text-amber-400">
                              {formatUsd(pt.expectedPnl, true)}
                            </span>
                            {pt.stakeUsd > 0 && (
                              <>
                                <span className="text-slate-400">Trade Result</span>
                                <span
                                  className={`text-right ${
                                    pt.won ? 'text-emerald-400' : 'text-rose-400'
                                  }`}
                                >
                                  {pt.won ? 'Won' : 'Lost'} {formatUsd(pt.pnl, true)} ({formatUsd(pt.stakeUsd)} stake)
                                </span>
                              </>
                            )}
                          </div>
                        </div>
                      );
                    }}
                  />
                  <ReferenceLine
                    y={baselineVal}
                    stroke="#64748b"
                    strokeDasharray="4 4"
                  />
                  <Area
                    type="monotone"
                    dataKey={realizedKey}
                    stroke={strokeColor}
                    strokeWidth={2}
                    fill="url(#forwardPnlFill)"
                    dot={(dotProps) => {
                      const { cx, cy, payload } = dotProps as {
                        cx?: number;
                        cy?: number;
                        payload?: (typeof chartData)[number];
                      };
                      if (
                        cx === undefined ||
                        cy === undefined ||
                        !payload ||
                        payload.won === null
                      ) {
                        return <g key={`empty-${payload?.idx ?? 0}`} />;
                      }
                      return (
                        <circle
                          key={`dot-${payload.idx}`}
                          cx={cx}
                          cy={cy}
                          r={3.5}
                          fill={payload.won ? '#10b981' : '#f43f5e'}
                          stroke="#0B0F17"
                          strokeWidth={1.5}
                        />
                      );
                    }}
                    activeDot={{ r: 5, stroke: '#0B0F17', strokeWidth: 2 }}
                  />
                  {settledBetCount > 0 && (
                    <Line
                      type="monotone"
                      dataKey={expectedKey}
                      stroke="#f59e0b"
                      strokeWidth={1.5}
                      strokeDasharray="4 4"
                      dot={false}
                    />
                  )}
                </ComposedChart>
              </ResponsiveContainer>
            </div>

            <div className="mt-3 pt-3 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-2 text-xs font-mono tabular-nums text-slate-400">
              <div>
                {settledBetCount > 0 ? (
                  <span>
                    {settledBetCount} settled bet{settledBetCount === 1 ? '' : 's'} ({ledger.stats.betsWon}W–
                    {ledger.stats.betsLost}L) · Staked {formatUsd(ledger.stats.totalStakedUsd)} · Max DD{' '}
                    {ledger.stats.maxDrawdownPct.toFixed(1)}% · ROI p={ledger.stats.roiPValue.toFixed(3)}
                  </span>
                ) : (
                  <span className="font-sans text-slate-400">
                    Baseline initialized at {formatUsd(startBankroll)} — settled recommended bets will plot automatically as Polymarket markets resolve.
                  </span>
                )}
              </div>
              {pendingBets.length > 0 && (
                <div className="text-amber-400">
                  {pendingBets.length} open bet{pendingBets.length === 1 ? '' : 's'} ·{' '}
                  {formatUsd(pendingStakeUsd)} staked (Exp {formatUsd(pendingEvUsd, true)} EV)
                </div>
              )}
            </div>
          </section>
        );
      })()}

      {/* Separate Shadow-Bet Mode Panel (Frozen S1–S4, $10 flat notional, excluded from bankroll) */}
      {ledger?.shadowStats && ledger.shadowStats.length > 0 && (
        <section className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Shadow-Bet Mode (Frozen S1–S4 · $10 Flat · Excluded from Bankroll)
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Evaluates looser rules alongside every Pick-10 capture (skips mid outside 20–80¢ or spread &gt; 2¢). Never places orders or alters live rules (4% EV, 0.25 Kelly, live β).
              </p>
            </div>
            <div className="text-[11px] font-mono tabular-nums text-slate-400 shrink-0">
              Price-path log: <span className="text-slate-200">{runtime?.pricePathCount ?? 0}</span> snapshots
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-800 bg-[#0E1420] text-slate-400 font-medium">
                  <th className="py-2 px-4 whitespace-nowrap">Variant</th>
                  <th className="py-2 px-4 whitespace-nowrap">Probability &amp; Fill Rule</th>
                  <th className="py-2 px-4 whitespace-nowrap">Threshold</th>
                  <th className="py-2 px-4 text-right whitespace-nowrap">Bets (W–L)</th>
                  <th className="py-2 px-4 text-right whitespace-nowrap">Skipped</th>
                  <th className="py-2 px-4 text-right whitespace-nowrap">Avg EV</th>
                  <th className="py-2 px-4 text-right whitespace-nowrap">Flat PnL ($10)</th>
                  <th className="py-2 px-4 text-right whitespace-nowrap">ROI</th>
                  <th className="py-2 px-4 text-right whitespace-nowrap">t-stat</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 font-mono tabular-nums">
                {[
                  ...ledger.shadowStats,
                  ...(ledger.shadowPartialStats ?? []).filter((p) => p.totalEvaluated > 0),
                ].map((sv) => {
                  const pnlColor =
                    sv.totalPnlUsd > 0
                      ? 'text-emerald-400'
                      : sv.totalPnlUsd < 0
                      ? 'text-rose-400'
                      : 'text-slate-300';
                  const tColor =
                    sv.tStat === null
                      ? 'text-slate-500'
                      : sv.tStat >= 2.0
                      ? 'text-emerald-400 font-semibold'
                      : sv.tStat <= -2.0
                      ? 'text-rose-400'
                      : 'text-slate-300';
                  return (
                    <tr
                      key={sv.id}
                      className={`hover:bg-slate-800/30 transition-colors ${
                        sv.exploratory ? 'bg-[#0E1420]/50 text-slate-400' : ''
                      }`}
                    >
                      <td className="py-2.5 px-4 whitespace-nowrap font-semibold text-slate-100">
                        <span>{sv.id}</span>
                        {sv.exploratory && (
                          <span
                            className="ml-2 text-[10px] font-sans font-medium uppercase tracking-wider text-amber-400/90"
                            title="Exploratory: scores the full-draft model with empty hero slots; excluded from decision rules until a partial-draft model is trained."
                          >
                            exploratory
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-4 font-sans text-slate-300">
                        <span>{sv.probabilityRule}</span>
                        <span className="text-slate-500 mx-1.5">·</span>
                        <span className="text-slate-400">{sv.priceRule}</span>
                      </td>
                      <td className="py-2.5 px-4 whitespace-nowrap text-slate-300 font-sans">
                        {sv.thresholdRule}
                      </td>
                      <td className="py-2.5 px-4 text-right whitespace-nowrap text-slate-200">
                        {sv.betsWon}–{sv.betsLost}
                        {sv.betsPending > 0 ? (
                          <span className="text-slate-500"> ({sv.betsPending} open)</span>
                        ) : null}
                      </td>
                      <td className="py-2.5 px-4 text-right whitespace-nowrap text-slate-400">
                        {sv.skippedCount}
                      </td>
                      <td className="py-2.5 px-4 text-right whitespace-nowrap text-slate-300">
                        {sv.avgEvPct !== null ? `+${sv.avgEvPct.toFixed(1)}%` : '—'}
                      </td>
                      <td className={`py-2.5 px-4 text-right whitespace-nowrap ${pnlColor}`}>
                        {sv.betsSettled > 0 ? formatUsd(sv.totalPnlUsd, true) : '—'}
                      </td>
                      <td className={`py-2.5 px-4 text-right whitespace-nowrap ${pnlColor}`}>
                        {sv.betsSettled > 0
                          ? `${sv.roiPct >= 0 ? '+' : ''}${sv.roiPct.toFixed(1)}%`
                          : '—'}
                      </td>
                      <td
                        className={`py-2.5 px-4 text-right whitespace-nowrap ${tColor}`}
                        title={
                          sv.stdErrorUsd !== null
                            ? `Mean ${formatUsd(sv.meanPnlUsd, true)} / SE $${sv.stdErrorUsd.toFixed(2)}`
                            : 'Requires at least 2 settled shadow bets'
                        }
                      >
                        {sv.tStat !== null ? `${sv.tStat >= 0 ? '+' : ''}${sv.tStat.toFixed(2)}` : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Captured Pick-10 Forward Ledger Table */}
      <section className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
        <div className="p-4 sm:px-5 border-b border-slate-800 flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div className="flex items-center gap-1 p-1 bg-[#0B0F17] border border-slate-800 rounded-md overflow-x-auto">
            {(
              [
                { id: 'all', label: `All (${ledger?.stats.totalCaptured ?? 0})` },
                { id: 'bets', label: `Bets (${ledger?.stats.betsPlacedTotal ?? 0})` },
                { id: 'pending', label: `Pending (${ledger?.stats.pendingCount ?? 0})` },
                { id: 'settled', label: `Settled (${ledger?.stats.settledMapsCount ?? 0})` },
                {
                  id: 'passed',
                  label: `Passed (${Math.max(0, (ledger?.stats.totalCaptured ?? 0) - (ledger?.stats.betsPlacedTotal ?? 0))})`,
                },
              ] as Array<{ id: FilterMode; label: string }>
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilterMode(tab.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  filterMode === tab.id
                    ? 'bg-slate-800 text-amber-400'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <div className="relative w-full md:w-64">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter team, league, or match ID..."
              className="w-full pl-8 pr-3 py-1.5 bg-[#0B0F17] border border-slate-800 rounded-md text-xs text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-amber-500"
            />
          </div>
        </div>

        {filteredEntries.length === 0 ? (
          <div className="p-10 text-center space-y-3">
            <div className="text-sm font-medium text-slate-200">
              {ledger && ledger.entries.length > 0
                ? 'No forward-test snapshots match this filter.'
                : 'Awaiting next Pick-10 lock on Polymarket'}
            </div>
            <p className="text-xs text-slate-400 max-w-xl mx-auto leading-relaxed">
              {ledger && ledger.entries.length > 0
                ? 'Try switching back to All or clearing the search filter.'
                : `The headless server worker polls live pro drafts every ${runtime?.draftPollIntervalSec ?? config?.pollIntervalSec ?? 3}s during active drafts (${runtime?.idlePollIntervalSec ?? 15}s idle) via Hawk.live, bypassing the 8s UI cache. It logs full pre-draft, per-pick, and post-pick-10 (+0/+30/+60/+120/+300s) L2 orderbook paths to price-path.jsonl, evaluates frozen shadow variants (S1–S4) alongside live rules, and settles automatically.`}
            </p>
            {(!ledger || ledger.entries.length === 0) && (
              <div className="pt-2">
                <button
                  type="button"
                  disabled={scanning || !modelState?.ready}
                  onClick={handleScanNow}
                  className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-slate-950 bg-amber-500 hover:bg-amber-400 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${scanning ? 'animate-spin' : ''}`} />
                  <span>Check Live Drafts Now</span>
                </button>
              </div>
            )}
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-800 bg-[#0E1420] text-slate-400 font-medium">
                  <th className="py-2.5 px-4 whitespace-nowrap">Captured</th>
                  <th className="py-2.5 px-4 whitespace-nowrap">Matchup &amp; Draft</th>
                  <th className="py-2.5 px-4 text-right whitespace-nowrap">Model vs Mid</th>
                  <th className="py-2.5 px-4 text-right whitespace-nowrap">Live CLOB Book</th>
                  <th className="py-2.5 px-4 text-right whitespace-nowrap">Decision &amp; Size</th>
                  <th className="py-2.5 px-4 text-right whitespace-nowrap">Settlement</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {filteredEntries.map((entry: ForwardLedgerEntry) => {
                  const chosenBook =
                    entry.pickSide === 'Dire' ? entry.direBook : entry.radiantBook;
                  const pickModelProb =
                    entry.pickSide === 'Dire'
                      ? 1 - entry.anchoredRadProb
                      : entry.anchoredRadProb;
                  const pickMid =
                    entry.pickSide === 'Dire' ? entry.marketMidDire : entry.marketMidRad;

                  return (
                    <tr
                      key={entry.id}
                      onClick={() => onInspectEntry?.(entry)}
                      title="Click to inspect full 5v5 draft, player stats, Glicko-2 ratings, and L2 orderbook"
                      className="hover:bg-slate-800/50 cursor-pointer transition-colors align-top group"
                    >
                      <td className="py-3 px-4 whitespace-nowrap font-mono tabular-nums">
                        <div className="text-slate-200 group-hover:text-amber-300 transition-colors">
                          {formatTimestamp(entry.capturedAt)}
                        </div>
                        <div className="text-[11px] text-slate-500 mt-0.5">
                          {formatGameClock(entry.gameTimeAtCapture)} · {entry.liveSource}
                        </div>
                      </td>

                      <td className="py-3 px-4 min-w-[230px]">
                        <div className="font-medium text-slate-100 flex items-center gap-2">
                          <span>
                            <span className="text-emerald-400/90">{entry.radiantName}</span>
                            <span className="text-slate-500 mx-1.5">vs</span>
                            <span className="text-red-400/90">{entry.direName}</span>
                          </span>
                          <span className="text-[11px] font-mono text-amber-400 opacity-80 group-hover:opacity-100">
                            Inspect →
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-400 mt-0.5">
                          {entry.polymarketMarketLabel} · {entry.leagueName}
                        </div>
                        <div className="text-[11px] text-slate-500 mt-1 truncate max-w-[300px]" title={`Rad: ${formatDraftHeroes(entry.radiantHeroes)} | Dire: ${formatDraftHeroes(entry.direHeroes)}`}>
                          R: {formatDraftHeroes(entry.radiantHeroes)} · D: {formatDraftHeroes(entry.direHeroes)}
                        </div>
                      </td>

                      <td className="py-3 px-4 text-right whitespace-nowrap font-mono tabular-nums">
                        <div className="text-slate-100">
                          {(pickModelProb * 100).toFixed(1)}%{' '}
                          <span className="text-slate-500">/</span> {(pickMid * 100).toFixed(1)}%
                        </div>
                        <div className="text-[11px] text-slate-400 mt-0.5">
                          Δz {entry.draftResidualLogit >= 0 ? '+' : ''}
                          {entry.draftResidualLogit.toFixed(2)} · β={entry.appliedDraftBeta.toFixed(2)}
                        </div>
                        {entry.draftPriceTrajectory?.drift7to10Cents !== null &&
                          entry.draftPriceTrajectory?.drift7to10Cents !== undefined && (
                            <div
                              className="text-[10px] text-slate-500 mt-0.5"
                              title={`Radiant Mid: P7 ${formatCents(entry.draftPriceTrajectory.pick7MidRad)} → P8 ${formatCents(entry.draftPriceTrajectory.pick8MidRad)} → P9 ${formatCents(entry.draftPriceTrajectory.pick9MidRad)} → P10 ${formatCents(entry.draftPriceTrajectory.pick10MidRad)}`}
                            >
                              Rad P7→10{' '}
                              {entry.draftPriceTrajectory.drift7to10Cents >= 0 ? '+' : ''}
                              {entry.draftPriceTrajectory.drift7to10Cents.toFixed(1)}¢
                            </div>
                          )}
                      </td>

                      <td className="py-3 px-4 text-right whitespace-nowrap font-mono tabular-nums">
                        <div className="text-slate-200">
                          Ask {formatCents(chosenBook.vwapAsk)}
                          <span className="text-slate-500"> / Bid </span>
                          {formatCents(chosenBook.bestBid)}
                        </div>
                        <div className="text-[11px] text-slate-400 mt-0.5">
                          {formatBookSourceLabel(chosenBook.source)}
                          {chosenBook.askDepth1cUsd !== null
                            ? ` · ${formatUsd(chosenBook.askDepth1cUsd)} (+1¢)`
                            : ''}
                          {entry.slippageCents !== null
                            ? ` · ${entry.slippageCents >= 0 ? '+' : ''}${entry.slippageCents.toFixed(1)}¢`
                            : ''}
                        </div>
                      </td>

                      <td className="py-3 px-4 text-right whitespace-nowrap font-mono tabular-nums">
                        {entry.pickSide === 'Pass' ? (
                          <>
                            <div className="text-slate-400 font-sans font-medium">Pass</div>
                            <div className="text-[11px] text-slate-500 mt-0.5 font-sans">
                              {entry.passReason || `EV ${entry.evPct.toFixed(1)}%`}
                            </div>
                          </>
                        ) : (
                          <>
                            <div className="text-amber-400 font-sans font-semibold">
                              Buy {entry.pickTeam}
                            </div>
                            <div className="text-[11px] text-slate-300 mt-0.5">
                              +{entry.evPct.toFixed(1)}% EV · {formatUsd(entry.intendedStakeUsd)} (
                              {entry.kellyPct.toFixed(1)}%)
                            </div>
                          </>
                        )}
                        {entry.shadowBets && (() => {
                          const active = (['S1', 'S2', 'S3', 'S4'] as const).filter(
                            (k) => entry.shadowBets![k].side !== 'Pass'
                          );
                          return (
                            <div
                              className="text-[10px] text-slate-500 mt-0.5"
                              title={(['S1', 'S2', 'S3', 'S4'] as const)
                                .map((k) => {
                                  const b = entry.shadowBets![k];
                                  return `${k}: ${
                                    b.side === 'Pass'
                                      ? `Pass (${b.skipReason ?? 'no_edge'})`
                                      : `${b.side} @ ${formatCents(b.price)} (${b.evPct !== null ? `+${b.evPct.toFixed(1)}%` : ''})`
                                  }`;
                                })
                                .join(' | ')}
                            >
                              Shadow: {active.length > 0 ? active.join(', ') : 'None'}
                            </div>
                          );
                        })()}
                      </td>

                      <td className="py-3 px-4 text-right whitespace-nowrap font-mono tabular-nums">
                        {entry.status === 'pending' && (
                          <>
                            <div className="text-slate-300 font-sans">Pending</div>
                            <div className="text-[11px] text-slate-500 mt-0.5">Auto-settles</div>
                          </>
                        )}
                        {entry.status === 'void' && (
                          <>
                            <div className="text-slate-500 font-sans">Void</div>
                            <div className="text-[11px] text-slate-600 mt-0.5">Unmatched &gt;14h</div>
                          </>
                        )}
                        {entry.status === 'settled' && (
                          <>
                            <div
                              className={
                                entry.pickSide === 'Pass'
                                  ? 'text-slate-300'
                                  : entry.won
                                  ? 'text-emerald-400 font-semibold'
                                  : 'text-red-400 font-semibold'
                              }
                            >
                              {entry.pickSide === 'Pass'
                                ? entry.actualRadiantWin
                                  ? 'Radiant Won'
                                  : 'Dire Won'
                                : `${entry.won ? 'Won' : 'Lost'} ${formatUsd(entry.pnlUsd, true)}`}
                            </div>
                            <div className="text-[11px] text-slate-500 mt-0.5">
                              Bal {formatUsd(entry.bankrollAfter)}
                              {typeof entry.feeUsd === 'number' && entry.feeUsd > 0
                                ? ` · Fee ${formatUsd(entry.feeUsd)}`
                                : ''}
                              {entry.settlementMethod === 'polymarket-resolution'
                                ? ' · Polymarket'
                                : entry.settledMatchId
                                ? ` · OD #${entry.settledMatchId}`
                                : ''}
                            </div>
                          </>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* AWS eu-west-2 24/7 Runbook (Collapsible) */}
      <section className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
        <button
          type="button"
          onClick={() => setShowAwsGuide((v) => !v)}
          className="w-full px-5 py-3.5 flex items-center justify-between gap-4 text-left hover:bg-slate-800/30 transition-colors"
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <Server className="w-4 h-4 text-slate-400 shrink-0" />
            <span className="text-sm font-medium text-slate-200">
              24/7 AWS eu-west-2 (London) EC2 Setup Guide
            </span>
            <span className="text-xs text-slate-500 hidden sm:inline">
              · Headless PM2 service with persistent disk ledger
            </span>
          </div>
          {showAwsGuide ? (
            <ChevronUp className="w-4 h-4 text-slate-400 shrink-0" />
          ) : (
            <ChevronDown className="w-4 h-4 text-slate-400 shrink-0" />
          )}
        </button>

        {showAwsGuide && (
          <div className="px-5 pb-5 pt-2 border-t border-slate-800 space-y-3">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <p className="text-xs text-slate-400 leading-relaxed">
                Deploy this exact server on a <span className="font-mono text-slate-200">t3.small</span>{' '}
                instance in <span className="font-mono text-slate-200">eu-west-2</span> (co-located near
                Polymarket&apos;s London CLOB infrastructure). No browser tab is required — the background
                worker runs inside Node.js and writes atomically to{' '}
                <span className="font-mono text-slate-200">./data/forward-ledger.json</span>.
              </p>
              <button
                type="button"
                onClick={handleCopyAws}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0 self-start sm:self-center"
              >
                {copiedAws ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-400" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    <span>Copy Commands</span>
                  </>
                )}
              </button>
            </div>
            <pre className="p-4 bg-[#0B0F17] border border-slate-800 rounded-md text-xs font-mono text-slate-300 overflow-x-auto leading-relaxed">
              {AWS_RUNBOOK_SNIPPET}
            </pre>
          </div>
        )}
      </section>
    </div>
  );
}
