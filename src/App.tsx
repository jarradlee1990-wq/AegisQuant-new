import {
  Activity,
  BrainCircuit,
  ClipboardCheck,
  Crosshair,
  GitCompareArrows,
  ListChecks,
  Menu,
  Radio,
  RefreshCw,
  TrendingUp,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ForwardLedgerView } from './components/ForwardLedgerView';
import { HeroSynergyView } from './components/HeroSynergyView';
import { LiveMarketsView } from './components/LiveMarketsView';
import {
  MatchPredictorView,
  type PendingLiveLoad,
  type PendingPolymarketLoad,
} from './components/MatchPredictorView';
import { NeuralNetworkView } from './components/NeuralNetworkView';
import { PolymarketBacktestView } from './components/PolymarketBacktestView';
import { ProMatchesView } from './components/ProMatchesView';
import {
  findMatchingPolymarketEvent,
  hasPolymarketArchiveMatch,
} from './ml/evMath';
import {
  buildTrainingDatasetAndKnowledgeBase,
  FEATURE_KEYS,
  type SeasonKnowledgeBase,
} from './ml/featureEngine';
import { DEFAULT_HYPERPARAMS, DotaMatchNeuralNet } from './ml/neuralNet';
import {
  fetchBootstrapData,
  fetchForwardLedger,
  fetchLiveProMatches,
  fetchPolymarketArchiveIndex,
  fetchPolymarketDota2Events,
  fetchTrainingDataset,
} from './services/openDotaClient';
import type {
  EpochMetrics,
  HeroStat,
  HyperParameters,
  LiveOpenDotaMatch,
  PolymarketArchiveEntry,
  PolymarketEvent,
  PolymarketMarketLine,
  ProMatchRecord,
  ProTeam,
  SelectedPolymarketOdds,
  TrainedModelSummary,
  TrainingSample,
} from './types/dota';

type WorkspaceTab =
  | 'predictor'
  | 'live-markets'
  | 'forward-ledger'
  | 'backtest'
  | 'neural-net'
  | 'synergy'
  | 'matches';

const NAV_ITEMS: Array<{
  id: WorkspaceTab;
  label: string;
  icon: typeof Crosshair;
}> = [
  { id: 'predictor', label: 'Match Predictor', icon: Crosshair },
  { id: 'live-markets', label: 'Live & Odds', icon: Radio },
  { id: 'forward-ledger', label: 'Forward Ledger', icon: ClipboardCheck },
  { id: 'backtest', label: 'Bankroll Backtest', icon: TrendingUp },
  { id: 'neural-net', label: 'Ensemble Lab', icon: BrainCircuit },
  { id: 'synergy', label: 'Hero Synergy', icon: GitCompareArrows },
  { id: 'matches', label: 'Pro Matches', icon: ListChecks },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('predictor');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [heroes, setHeroes] = useState<HeroStat[]>([]);
  const [teams, setTeams] = useState<ProTeam[]>([]);
  const [proPlayerNames, setProPlayerNames] = useState<Record<number, string>>({});
  const [matches, setMatches] = useState<ProMatchRecord[]>([]);
  const [datasetLimit, setDatasetLimit] = useState<number>(1000);

  const [loadingBootstrap, setLoadingBootstrap] = useState(true);
  const [loadingDataset, setLoadingDataset] = useState(false);
  const [lastUpdatedAt, setLastUpdatedAt] = useState<number | null>(null);
  const [lastNewMatchCount, setLastNewMatchCount] = useState<number | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [samples, setSamples] = useState<TrainingSample[]>([]);
  const [kb, setKb] = useState<SeasonKnowledgeBase | null>(null);

  const neuralNetRef = useRef<DotaMatchNeuralNet>(new DotaMatchNeuralNet());
  const [hyperParams, setHyperParams] = useState<HyperParameters>(DEFAULT_HYPERPARAMS);
  const [isTraining, setIsTraining] = useState(false);
  const [trainProgress, setTrainProgress] = useState(0);
  const [liveHistory, setLiveHistory] = useState<EpochMetrics[]>([]);
  const [modelSummary, setModelSummary] = useState<TrainedModelSummary | null>(null);
  const [modelVersion, setModelVersion] = useState(0);

  const [liveMatches, setLiveMatches] = useState<LiveOpenDotaMatch[]>([]);
  const [polymarketEvents, setPolymarketEvents] = useState<PolymarketEvent[]>([]);
  const [polymarketArchiveEntries, setPolymarketArchiveEntries] = useState<PolymarketArchiveEntry[]>([]);
  const [archiveIndexLoaded, setArchiveIndexLoaded] = useState(false);
  const [loadingLive, setLoadingLive] = useState(false);
  const [autoRefreshLive, setAutoRefreshLive] = useState(true);
  const [lastLiveSync, setLastLiveSync] = useState<number | null>(null);

  const [inspectedMatch, setInspectedMatch] = useState<ProMatchRecord | null>(null);
  const [pendingLiveLoad, setPendingLiveLoad] = useState<PendingLiveLoad | null>(null);
  const [pendingPolymarketLoad, setPendingPolymarketLoad] = useState<PendingPolymarketLoad | null>(null);
  const [forwardSummary, setForwardSummary] = useState<{ pending: number; total: number }>({
    pending: 0,
    total: 0,
  });

  // Only show live matches that have an active Polymarket market
  const polymarketLiveMatches = useMemo(() => {
    if (polymarketEvents.length === 0) return [];
    return liveMatches.filter(
      (lm) =>
        findMatchingPolymarketEvent(
          lm.radiant_name,
          lm.dire_name,
          polymarketEvents,
          'map',
          lm.map_number
        ) !== null
    );
  }, [liveMatches, polymarketEvents]);

  // Only show archived/finished pro matches that had a real Polymarket market
  const polymarketArchiveMatches = useMemo(() => {
    if (!archiveIndexLoaded) return [];
    return matches.filter((m) =>
      hasPolymarketArchiveMatch(
        m.radiant_name,
        m.dire_name,
        m.start_time,
        polymarketArchiveEntries,
        polymarketEvents
      )
    );
  }, [matches, polymarketArchiveEntries, polymarketEvents, archiveIndexLoaded]);

  const runTraining = useCallback(
    async (targetSamples: TrainingSample[], hp: HyperParameters) => {
      if (targetSamples.length < 20) return;
      setIsTraining(true);
      setTrainProgress(0);
      setLiveHistory([]);
      try {
        const summary = await neuralNetRef.current.trainAsync(
          targetSamples,
          hp,
          (metric, pct) => {
            setTrainProgress(pct);
            setLiveHistory((prev) => [...prev, metric]);
          }
        );
        setModelSummary(summary);
        setModelVersion((v) => v + 1);
      } catch (err) {
        setErrorMessage(err instanceof Error ? err.message : 'Model training failed.');
      } finally {
        setIsTraining(false);
      }
    },
    []
  );

  const loadInitialData = useCallback(
    async (limit: number) => {
      setLoadingBootstrap(true);
      setErrorMessage(null);
      try {
        const payload = await fetchBootstrapData(limit);
        setHeroes(payload.heroes);
        setTeams(payload.teams);
        setProPlayerNames(payload.proPlayerNames);
        setMatches(payload.matches);
        setLastUpdatedAt(payload.fetchedAt || Date.now());
        setLastNewMatchCount(null);

        const built = buildTrainingDatasetAndKnowledgeBase(
          payload.matches,
          payload.heroes,
          payload.teams
        );
        setSamples(built.samples);
        setKb(built.kb);
        setLoadingBootstrap(false);

        await runTraining(built.samples, DEFAULT_HYPERPARAMS);
      } catch (err) {
        setErrorMessage(
          err instanceof Error
            ? err.message
            : 'Unable to load OpenDota professional match data.'
        );
        setLoadingBootstrap(false);
      }
    },
    [runTraining]
  );

  useEffect(() => {
    loadInitialData(1000);
  }, [loadInitialData]);

  const handleDatasetSizeChange = async (newLimit: number) => {
    setDatasetLimit(newLimit);
    setLoadingDataset(true);
    setErrorMessage(null);
    try {
      const res = await fetchTrainingDataset(newLimit, false);
      setMatches(res.matches);
      setLastUpdatedAt(res.fetchedAt || Date.now());
      setLastNewMatchCount(null);
      const built = buildTrainingDatasetAndKnowledgeBase(res.matches, heroes, teams);
      setSamples(built.samples);
      setKb(built.kb);
      setLoadingDataset(false);
      await runTraining(built.samples, hyperParams);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to refresh OpenDota dataset.');
      setLoadingDataset(false);
    }
  };

  const syncPolymarketArchiveIndex = useCallback(async (forceRefresh = false) => {
    try {
      const res = await fetchPolymarketArchiveIndex(forceRefresh);
      if (res && Array.isArray(res.entries)) {
        setPolymarketArchiveEntries(res.entries);
      }
    } catch {
      // keep existing index on transient failure
    } finally {
      setArchiveIndexLoaded(true);
    }
  }, []);

  const handleRefreshRecentMatches = async () => {
    if (loadingDataset || isTraining || loadingBootstrap) return;
    setLoadingDataset(true);
    setErrorMessage(null);
    try {
      const existingIds = new Set(matches.map((m) => m.match_id));
      const [res] = await Promise.all([
        fetchTrainingDataset(datasetLimit, true),
        syncPolymarketArchiveIndex(true),
      ]);
      const newlyAdded = res.matches.filter((m) => !existingIds.has(m.match_id)).length;
      setMatches(res.matches);
      setLastUpdatedAt(res.fetchedAt || Date.now());
      setLastNewMatchCount(newlyAdded);
      const built = buildTrainingDatasetAndKnowledgeBase(res.matches, heroes, teams);
      setSamples(built.samples);
      setKb(built.kb);
      setLoadingDataset(false);
      await runTraining(built.samples, hyperParams);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : 'Unable to update recent matches from OpenDota.'
      );
      setLoadingDataset(false);
    }
  };

  const syncLatestProMatchesOnly = useCallback(async (): Promise<{
    matches: ProMatchRecord[];
    samples: TrainingSample[];
  }> => {
    try {
      const existingIds = new Set(matches.map((m) => m.match_id));
      const [res] = await Promise.all([
        fetchTrainingDataset(datasetLimit, true),
        syncPolymarketArchiveIndex(true),
      ]);
      const newlyAdded = res.matches.filter((m) => !existingIds.has(m.match_id)).length;
      const built = buildTrainingDatasetAndKnowledgeBase(res.matches, heroes, teams);
      setMatches(res.matches);
      setSamples(built.samples);
      setKb(built.kb);
      setLastUpdatedAt(res.fetchedAt || Date.now());
      setLastNewMatchCount(newlyAdded);
      return { matches: res.matches, samples: built.samples };
    } catch {
      return { matches, samples };
    }
  }, [datasetLimit, heroes, teams, matches, samples, syncPolymarketArchiveIndex]);

  const syncInFlightRef = useRef(false);

  const syncLiveAndOdds = useCallback(async (forceRefresh = false, silent = false) => {
    if (syncInFlightRef.current && silent) return;
    syncInFlightRef.current = true;
    if (!silent) setLoadingLive(true);
    try {
      const [liveRes, polyRes] = await Promise.all([
        fetchLiveProMatches(forceRefresh).catch(() => null),
        fetchPolymarketDota2Events(forceRefresh).catch(() => null),
      ]);
      if (liveRes && Array.isArray(liveRes.matches)) {
        setLiveMatches(liveRes.matches);
      }
      if (polyRes && Array.isArray(polyRes.events)) {
        setPolymarketEvents(polyRes.events);
      }
      if (liveRes || polyRes) {
        setLastLiveSync(Date.now());
      }
    } finally {
      syncInFlightRef.current = false;
      if (!silent) setLoadingLive(false);
    }
  }, []);

  const refreshPolymarketOddsSilent = useCallback(async () => {
    try {
      const polyRes = await fetchPolymarketDota2Events(true);
      if (polyRes && Array.isArray(polyRes.events)) {
        setPolymarketEvents(polyRes.events);
        setLastLiveSync(Date.now());
      }
    } catch {
      // keep existing odds on transient error
    }
  }, []);

  useEffect(() => {
    syncLiveAndOdds(false, true);
    syncPolymarketArchiveIndex(false);
    fetchForwardLedger()
      .then((res) => {
        setForwardSummary({
          pending: res.stats.pendingCount,
          total: res.stats.totalCaptured,
        });
      })
      .catch(() => {
        // ignore initial ledger poll failure
      });
  }, [syncLiveAndOdds, syncPolymarketArchiveIndex]);

  useEffect(() => {
    if (activeTab === 'live-markets') {
      syncLiveAndOdds(true, true);
    }
  }, [activeTab, syncLiveAndOdds]);

  useEffect(() => {
    if (!autoRefreshLive) return;
    const pollMs = activeTab === 'predictor' || activeTab === 'live-markets' ? 10000 : 30000;
    const interval = setInterval(() => {
      syncLiveAndOdds(true, true);
    }, pollMs);
    return () => clearInterval(interval);
  }, [autoRefreshLive, activeTab, syncLiveAndOdds]);

  const handleInspectMatch = (match: ProMatchRecord) => {
    setInspectedMatch(match);
    setActiveTab('predictor');
  };

  const handleLoadLiveMatch = (
    liveMatch: LiveOpenDotaMatch,
    matchedOdds: SelectedPolymarketOdds | null
  ) => {
    setPendingLiveLoad({ liveMatch, matchedOdds });
    setActiveTab('predictor');
  };

  const handleLoadPolymarketMatch = (
    event: PolymarketEvent,
    market: PolymarketMarketLine,
    teamA: ProTeam | null,
    teamB: ProTeam | null
  ) => {
    setPendingPolymarketLoad({ event, market, teamA, teamB });
    setActiveTab('predictor');
  };

  const activeNavLabel = NAV_ITEMS.find((n) => n.id === activeTab)?.label ?? 'Match Predictor';

  return (
    <div className="min-h-screen flex bg-[#0B0F17] text-slate-100">
      {/* Desktop Left Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-60 lg:shrink-0 border-r border-slate-800 bg-[#0E1420]">
        <div className="h-14 px-5 flex items-center border-b border-slate-800">
          <span className="text-base font-bold tracking-tight text-slate-100 whitespace-nowrap shrink-0">
            Aegis Quant
          </span>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1" aria-label="Workspace navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center justify-between gap-2 px-3 py-2.5 text-sm font-medium rounded-md transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-slate-800/90 text-amber-400'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/40'
                }`}
              >
                <span className="flex items-center gap-3 min-w-0">
                  <Icon className="w-4 h-4 shrink-0" />
                  <span>{item.label}</span>
                </span>
                {item.id === 'live-markets' && polymarketLiveMatches.length > 0 && (
                  <span className="text-[11px] font-mono tabular-nums font-semibold text-emerald-400">
                    {polymarketLiveMatches.length} live
                  </span>
                )}
                {item.id === 'forward-ledger' && forwardSummary.total > 0 && (
                  <span className="text-[11px] font-mono tabular-nums text-slate-400">
                    {forwardSummary.pending > 0
                      ? `${forwardSummary.pending} open`
                      : `${forwardSummary.total}`}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Quiet Model Diagnostics Footer in Sidebar */}
        <div className="p-4 border-t border-slate-800 space-y-2 text-xs">
          <div className="font-medium text-slate-300">Stacked Post-Draft Engine</div>
          <div className="space-y-1 text-slate-400 font-mono tabular-nums">
            <div className="flex justify-between">
              <span>100% Refit N</span>
              <span className="text-slate-200">
                {modelSummary ? modelSummary.productionTrainCount : matches.length}
              </span>
            </div>
            <div className="flex justify-between">
              <span>OOF Accuracy</span>
              <span className="text-emerald-400">
                {modelSummary
                  ? `${(modelSummary.finalValAcc * 100).toFixed(1)}%`
                  : isTraining
                  ? `${trainProgress}%`
                  : '—'}
              </span>
            </div>
            <div className="flex justify-between">
              <span>OOF ROC-AUC</span>
              <span className="text-slate-200">
                {modelSummary ? modelSummary.rocAuc.toFixed(3) : '—'}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Stack Mix</span>
              <span className="text-slate-300">
                {modelSummary
                  ? `${Math.round(modelSummary.stackWeights.logistic * 100)}/${Math.round(
                      modelSummary.stackWeights.gbdt * 100
                    )}/${Math.round(modelSummary.stackWeights.neural * 100)}`
                  : `${FEATURE_KEYS.length}f · 3-fam`}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Calibration</span>
              <span className="text-amber-400">
                {modelSummary ? `T = ${modelSummary.calibrationTemp.toFixed(2)}` : '—'}
              </span>
            </div>
          </div>
        </div>
      </aside>

      {/* Mobile Navigation Drawer */}
      {mobileNavOpen && (
        <div
          className="fixed inset-0 z-50 lg:hidden bg-black/70 flex"
          onClick={() => setMobileNavOpen(false)}
        >
          <div
            className="w-64 bg-[#0E1420] border-r border-slate-800 flex flex-col"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="h-14 px-5 flex items-center justify-between border-b border-slate-800">
              <span className="text-base font-bold text-slate-100 whitespace-nowrap">
                Aegis Quant
              </span>
              <button
                type="button"
                onClick={() => setMobileNavOpen(false)}
                aria-label="Close navigation menu"
                className="p-1.5 text-slate-400 hover:text-slate-100"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="p-3 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setActiveTab(item.id);
                      setMobileNavOpen(false);
                    }}
                    className={`w-full flex items-center justify-between gap-2 px-3 py-2.5 text-sm font-medium rounded-md transition-colors ${
                      active
                        ? 'bg-slate-800 text-amber-400'
                        : 'text-slate-400 hover:text-slate-100'
                    }`}
                  >
                    <span className="flex items-center gap-3 min-w-0">
                      <Icon className="w-4 h-4 shrink-0" />
                      <span>{item.label}</span>
                    </span>
                    {item.id === 'live-markets' && polymarketLiveMatches.length > 0 && (
                      <span className="text-[11px] font-mono tabular-nums font-semibold text-emerald-400">
                        {polymarketLiveMatches.length} live
                      </span>
                    )}
                    {item.id === 'forward-ledger' && forwardSummary.total > 0 && (
                      <span className="text-[11px] font-mono tabular-nums text-slate-400">
                        {forwardSummary.pending > 0
                          ? `${forwardSummary.pending} open`
                          : `${forwardSummary.total}`}
                      </span>
                    )}
                  </button>
                );
              })}
            </nav>
          </div>
        </div>
      )}

      {/* Main Content Shell */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar Contract: Breadcrumb on left, 1 primary action on right */}
        <header className="h-14 px-4 sm:px-6 border-b border-slate-800 bg-[#0B0F17] flex items-center justify-between gap-8 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation menu"
              className="lg:hidden p-1.5 text-slate-400 hover:text-slate-100 rounded-md hover:bg-slate-800"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0 truncate">
              <span className="text-slate-400 whitespace-nowrap">Aegis Quant</span>
              <span className="text-slate-600" aria-hidden="true">/</span>
              <span className="font-semibold text-slate-100 truncate">{activeNavLabel}</span>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              disabled={isTraining || loadingBootstrap || samples.length < 20}
              onClick={() => runTraining(samples, hyperParams)}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-slate-950 bg-amber-500 hover:bg-amber-400 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              {isTraining ? (
                <>
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                  <span>Training {trainProgress}%</span>
                </>
              ) : (
                <>
                  <Activity className="w-3.5 h-3.5" />
                  <span>Retrain Model</span>
                </>
              )}
            </button>
          </div>
        </header>

        {/* Main Workspace Viewport */}
        <main className="flex-1 p-4 sm:p-6 max-w-[1440px] w-full mx-auto">
          {errorMessage && (
            <div className="mb-6 p-4 bg-red-950/40 border border-red-900/60 rounded-lg flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="text-sm text-red-200">{errorMessage}</div>
              <button
                type="button"
                onClick={() => loadInitialData(datasetLimit)}
                className="px-3 py-1.5 text-xs font-medium text-red-100 bg-red-900/60 hover:bg-red-800/70 rounded-md transition-colors whitespace-nowrap shrink-0"
              >
                Retry OpenDota Sync
              </button>
            </div>
          )}

          {loadingBootstrap ? (
            <div className="space-y-6">
              <div className="bg-[#111827] border border-slate-800 rounded-lg p-6">
                <div className="flex items-center gap-3 text-sm font-medium text-slate-200">
                  <RefreshCw className="w-4 h-4 animate-spin text-amber-400" />
                  <span>
                    Fetching live professional matches, team Elo ratings, hero statistics, and player histories from OpenDota...
                  </span>
                </div>
                <div className="mt-5 grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="h-28 bg-slate-800/60 rounded animate-pulse" />
                  <div className="h-28 bg-slate-800/60 rounded animate-pulse" />
                </div>
              </div>
              <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
                <div className="h-96 bg-[#111827] border border-slate-800 rounded-lg animate-pulse" />
                <div className="h-96 bg-[#111827] border border-slate-800 rounded-lg animate-pulse" />
              </div>
            </div>
          ) : (
            <>
              {activeTab === 'predictor' && (
                <MatchPredictorView
                  heroes={heroes}
                  teams={teams}
                  matches={matches}
                  archiveMatches={polymarketArchiveMatches}
                  liveMatches={polymarketLiveMatches}
                  loadingLive={loadingLive}
                  onRefreshLive={() => syncLiveAndOdds(true, false)}
                  onSilentRefreshOdds={refreshPolymarketOddsSilent}
                  proPlayerNames={proPlayerNames}
                  kb={kb}
                  samples={samples}
                  neuralNet={neuralNetRef.current}
                  modelVersion={modelVersion}
                  inspectedMatch={inspectedMatch}
                  onClearInspectedMatch={() => setInspectedMatch(null)}
                  onRefreshMatches={handleRefreshRecentMatches}
                  refreshingMatches={loadingDataset}
                  polymarketEvents={polymarketEvents}
                  pendingLiveLoad={pendingLiveLoad}
                  onClearPendingLiveLoad={() => setPendingLiveLoad(null)}
                  pendingPolymarketLoad={pendingPolymarketLoad}
                  onClearPendingPolymarketLoad={() => setPendingPolymarketLoad(null)}
                />
              )}

              {activeTab === 'live-markets' && (
                <LiveMarketsView
                  liveMatches={polymarketLiveMatches}
                  polymarketEvents={polymarketEvents}
                  heroes={heroes}
                  teams={teams}
                  kb={kb}
                  neuralNet={neuralNetRef.current}
                  modelVersion={modelVersion}
                  loadingLive={loadingLive}
                  autoRefresh={autoRefreshLive}
                  onToggleAutoRefresh={() => setAutoRefreshLive((v) => !v)}
                  onRefreshAll={() => syncLiveAndOdds(true)}
                  lastLiveSync={lastLiveSync}
                  onLoadLiveMatch={handleLoadLiveMatch}
                  onLoadPolymarketMatch={handleLoadPolymarketMatch}
                />
              )}

              {activeTab === 'forward-ledger' && (
                <ForwardLedgerView
                  heroes={heroes}
                  onLedgerSummaryChange={setForwardSummary}
                />
              )}

              {activeTab === 'backtest' && (
                <PolymarketBacktestView
                  matches={matches}
                  samples={samples}
                  heroes={heroes}
                  teams={teams}
                  hyperParams={hyperParams}
                  onSyncLatestMatches={syncLatestProMatchesOnly}
                />
              )}

              {activeTab === 'neural-net' && (
                <NeuralNetworkView
                  matches={matches}
                  datasetLimit={datasetLimit}
                  loadingDataset={loadingDataset}
                  onChangeDatasetLimit={handleDatasetSizeChange}
                  onRefreshMatches={handleRefreshRecentMatches}
                  lastUpdatedAt={lastUpdatedAt}
                  lastNewMatchCount={lastNewMatchCount}
                  hyperParams={hyperParams}
                  onChangeHyperParams={setHyperParams}
                  isTraining={isTraining}
                  trainProgress={trainProgress}
                  liveHistory={liveHistory}
                  modelSummary={modelSummary}
                  onTrain={() => runTraining(samples, hyperParams)}
                />
              )}

              {activeTab === 'synergy' && <HeroSynergyView heroes={heroes} kb={kb} />}

              {activeTab === 'matches' && (
                <ProMatchesView
                  matches={polymarketArchiveMatches}
                  loadingArchive={!archiveIndexLoaded}
                  heroes={heroes}
                  modelSummary={modelSummary}
                  onInspectMatch={handleInspectMatch}
                  onRefreshMatches={handleRefreshRecentMatches}
                  refreshingMatches={loadingDataset}
                  lastUpdatedAt={lastUpdatedAt}
                  lastNewMatchCount={lastNewMatchCount}
                />
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
