import {
  BrainCircuit,
  ClipboardCheck,
  Menu,
  RefreshCw,
  Swords,
  TrendingUp,
  X,
} from 'lucide-react';
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { ForwardLedgerView } from './components/ForwardLedgerView';
import { GameHubView } from './components/GameHubView';
import { buildTrainingDatasetAndKnowledgeBase } from './ml/featureEngine';
import { DEFAULT_HYPERPARAMS, DotaMatchNeuralNet } from './ml/neuralNet';
import { fetchBootstrapData, fetchTrainingDataset } from './services/openDotaClient';
import type {
  EpochMetrics,
  ForwardLedgerEntry,
  ForwardLedgerResponse,
  GameBoardResponse,
  HeroStat,
  HyperParameters,
  ProMatchRecord,
  ProTeam,
  TrainedModelSummary,
  TrainingSample,
} from './types/dota';

const PolymarketBacktestView = lazy(() =>
  import('./components/PolymarketBacktestView').then((m) => ({
    default: m.PolymarketBacktestView,
  }))
);

const NeuralNetworkView = lazy(() =>
  import('./components/NeuralNetworkView').then((m) => ({
    default: m.NeuralNetworkView,
  }))
);

type WorkspaceTab = 'games' | 'forward-ledger' | 'backtest' | 'neural-net';

export const APP_VERSION = 'v2.7.1';

const NAV_ITEMS: Array<{
  id: WorkspaceTab;
  label: string;
  icon: typeof ClipboardCheck;
}> = [
  { id: 'games', label: 'Games & Matchups', icon: Swords },
  { id: 'forward-ledger', label: 'Forward Ledger', icon: ClipboardCheck },
  { id: 'backtest', label: 'Bankroll Backtest', icon: TrendingUp },
  { id: 'neural-net', label: 'Model Lab', icon: BrainCircuit },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('games');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  // Cached server snapshots so switching between Games & Forward Ledger is instantaneous
  const [cachedBoard, setCachedBoard] = useState<GameBoardResponse | null>(null);
  const [cachedLedger, setCachedLedger] = useState<ForwardLedgerResponse | null>(null);
  const [inspectedLedgerEntry, setInspectedLedgerEntry] = useState<ForwardLedgerEntry | null>(null);

  // Lazy-loaded historical dataset (fetched ONLY when Backtest or Model Lab is opened)
  const [heroes, setHeroes] = useState<HeroStat[]>([]);
  const [teams, setTeams] = useState<ProTeam[]>([]);
  const [matches, setMatches] = useState<ProMatchRecord[]>([]);
  const [samples, setSamples] = useState<TrainingSample[]>([]);
  const [datasetLimit, setDatasetLimit] = useState<number>(1000);
  const [datasetLoaded, setDatasetLoaded] = useState(false);
  const [loadingBootstrap, setLoadingBootstrap] = useState(false);
  const [loadingDataset, setLoadingDataset] = useState(false);
  const [lastUpdatedAt, setLastUpdatedAt] = useState<number | null>(null);
  const [lastNewMatchCount, setLastNewMatchCount] = useState<number | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // On-demand browser trainer (only runs when Model Lab is opened)
  const neuralNetRef = useRef<DotaMatchNeuralNet>(new DotaMatchNeuralNet());
  const [hyperParams, setHyperParams] = useState<HyperParameters>(DEFAULT_HYPERPARAMS);
  const [isTraining, setIsTraining] = useState(false);
  const [trainProgress, setTrainProgress] = useState(0);
  const [liveHistory, setLiveHistory] = useState<EpochMetrics[]>([]);
  const [modelSummary, setModelSummary] = useState<TrainedModelSummary | null>(null);

  const bootstrapInFlightRef = useRef(false);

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
      } catch (err) {
        setErrorMessage(err instanceof Error ? err.message : 'Model training failed.');
      } finally {
        setIsTraining(false);
      }
    },
    []
  );

  const ensureDatasetLoaded = useCallback(
    async (limit: number): Promise<TrainingSample[] | null> => {
      if (datasetLoaded) return samples;
      if (bootstrapInFlightRef.current) return null;
      bootstrapInFlightRef.current = true;
      setLoadingBootstrap(true);
      setErrorMessage(null);
      try {
        const payload = await fetchBootstrapData(limit);
        const built = buildTrainingDatasetAndKnowledgeBase(
          payload.matches,
          payload.heroes,
          payload.teams
        );
        setHeroes(payload.heroes);
        setTeams(payload.teams);
        setMatches(payload.matches);
        setSamples(built.samples);
        setLastUpdatedAt(payload.fetchedAt || Date.now());
        setLastNewMatchCount(null);
        setDatasetLoaded(true);
        return built.samples;
      } catch (err) {
        setErrorMessage(
          err instanceof Error
            ? err.message
            : 'Unable to load OpenDota professional match data.'
        );
        return null;
      } finally {
        bootstrapInFlightRef.current = false;
        setLoadingBootstrap(false);
      }
    },
    [datasetLoaded, samples]
  );

  // Lazy-fetch OpenDota dataset only when user visits Backtest or Model Lab
  useEffect(() => {
    if (activeTab === 'backtest') {
      void ensureDatasetLoaded(datasetLimit);
    } else if (activeTab === 'neural-net') {
      void ensureDatasetLoaded(datasetLimit).then((loadedSamples) => {
        if (loadedSamples && loadedSamples.length >= 20 && !modelSummary && !isTraining) {
          void runTraining(loadedSamples, hyperParams);
        }
      });
    }
  }, [activeTab, datasetLimit, ensureDatasetLoaded, hyperParams, isTraining, modelSummary, runTraining]);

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
      setLoadingDataset(false);
      await runTraining(built.samples, hyperParams);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to refresh OpenDota dataset.');
      setLoadingDataset(false);
    }
  };

  const handleRefreshRecentMatches = async () => {
    if (loadingDataset || isTraining || loadingBootstrap) return;
    setLoadingDataset(true);
    setErrorMessage(null);
    try {
      const existingIds = new Set(matches.map((m) => m.match_id));
      const res = await fetchTrainingDataset(datasetLimit, true);
      const newlyAdded = res.matches.filter((m) => !existingIds.has(m.match_id)).length;
      setMatches(res.matches);
      setLastUpdatedAt(res.fetchedAt || Date.now());
      setLastNewMatchCount(newlyAdded);
      const built = buildTrainingDatasetAndKnowledgeBase(res.matches, heroes, teams);
      setSamples(built.samples);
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
      const res = await fetchTrainingDataset(datasetLimit, true);
      const newlyAdded = res.matches.filter((m) => !existingIds.has(m.match_id)).length;
      const built = buildTrainingDatasetAndKnowledgeBase(res.matches, heroes, teams);
      setMatches(res.matches);
      setSamples(built.samples);
      setLastUpdatedAt(res.fetchedAt || Date.now());
      setLastNewMatchCount(newlyAdded);
      return { matches: res.matches, samples: built.samples };
    } catch {
      return { matches, samples };
    }
  }, [datasetLimit, heroes, teams, matches, samples]);

  const activeNavLabel = NAV_ITEMS.find((n) => n.id === activeTab)?.label ?? 'Forward Ledger';
  const serverModel = cachedLedger?.modelState;
  const serverStats = cachedLedger?.stats;

  const renderLazyFallback = (label: string) => (
    <div className="bg-[#111827] border border-slate-800 rounded-lg p-6">
      <div className="flex items-center gap-3 text-sm text-slate-300">
        <RefreshCw className="w-4 h-4 animate-spin text-amber-400" />
        <span>{label}</span>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-[#0B0F17] text-slate-100">
      {/* Desktop Left Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-60 lg:shrink-0 border-r border-slate-800 bg-[#0E1420]">
        <div className="h-14 px-5 flex items-center justify-between border-b border-slate-800">
          <span className="text-base font-bold tracking-tight text-slate-100 whitespace-nowrap shrink-0">
            Aegis Quant
          </span>
          <span className="text-[11px] font-mono tabular-nums text-amber-400">
            {APP_VERSION}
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
                {item.id === 'games' && cachedBoard && (
                  <span className="text-[11px] font-mono tabular-nums text-slate-400">
                    {cachedBoard.liveGames.length > 0
                      ? `${cachedBoard.liveGames.length} live`
                      : `${cachedBoard.upcomingGames.length}`}
                  </span>
                )}
                {item.id === 'forward-ledger' && serverStats && serverStats.totalCaptured > 0 && (
                  <span className="text-[11px] font-mono tabular-nums text-slate-400">
                    {serverStats.pendingCount > 0
                      ? `${serverStats.pendingCount} open`
                      : `${serverStats.totalCaptured}`}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Quiet Server Engine Summary in Sidebar */}
        <div className="p-4 border-t border-slate-800 space-y-2 text-xs">
          <div className="font-medium text-slate-300">24/7 Headless Engine</div>
          <div className="space-y-1 text-slate-400 font-mono tabular-nums">
            <div className="flex justify-between">
              <span>Patch</span>
              <span className="text-slate-200">
                {serverModel?.patchName || cachedBoard?.patchName || '—'}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Train N</span>
              <span className="text-slate-200">
                {serverModel?.trainingMatchCount || '—'}
              </span>
            </div>
            <div className="flex justify-between">
              <span>OOF Acc</span>
              <span className="text-emerald-400">
                {serverModel?.ready ? `${(serverModel.oofAcc * 100).toFixed(1)}%` : '—'}
              </span>
            </div>
            <div className="flex justify-between">
              <span>OOF AUC</span>
              <span className="text-slate-200">
                {serverModel?.ready ? serverModel.oofRocAuc.toFixed(3) : '—'}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Draft β</span>
              <span className="text-amber-400">
                {serverModel?.ready
                  ? serverModel.learnedBeta.toFixed(2)
                  : cachedBoard?.modelReady
                  ? cachedBoard.learnedBeta.toFixed(2)
                  : '—'}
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
                Aegis Quant <span className="text-xs font-mono text-amber-400 ml-1">{APP_VERSION}</span>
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
                    {item.id === 'forward-ledger' && serverStats && serverStats.totalCaptured > 0 && (
                      <span className="text-[11px] font-mono tabular-nums text-slate-400">
                        {serverStats.pendingCount > 0
                          ? `${serverStats.pendingCount} open`
                          : `${serverStats.totalCaptured}`}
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

          <div className="flex items-center gap-3 shrink-0 text-xs font-mono tabular-nums text-slate-400">
            {cachedBoard && (
              <span className="hidden sm:inline whitespace-nowrap">
                {cachedBoard.liveGames.length} live · {cachedBoard.upcomingGames.length} upcoming
              </span>
            )}
            <span className="text-slate-500">{APP_VERSION}</span>
          </div>
        </header>

        {/* Main Workspace Viewport */}
        <main className="flex-1 p-4 sm:p-6 max-w-[1440px] w-full mx-auto">
          {errorMessage && activeTab !== 'games' && activeTab !== 'forward-ledger' && (
            <div className="mb-6 p-4 bg-red-950/40 border border-red-900/60 rounded-lg flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="text-sm text-red-200">{errorMessage}</div>
              <button
                type="button"
                onClick={() => void ensureDatasetLoaded(datasetLimit)}
                className="px-3 py-1.5 text-xs font-medium text-red-100 bg-red-900/60 hover:bg-red-800/70 rounded-md transition-colors whitespace-nowrap shrink-0"
              >
                Retry OpenDota Sync
              </button>
            </div>
          )}

          {activeTab === 'games' && (
            <GameHubView
              initialBoard={cachedBoard}
              onBoardUpdated={setCachedBoard}
              inspectedLedgerEntry={inspectedLedgerEntry}
              onClearInspectedLedgerEntry={() => setInspectedLedgerEntry(null)}
            />
          )}

          {activeTab === 'forward-ledger' && (
            <ForwardLedgerView
              initialLedger={cachedLedger}
              onLedgerUpdated={setCachedLedger}
              onInspectEntry={(entry) => {
                setInspectedLedgerEntry(entry);
                setActiveTab('games');
              }}
            />
          )}

          {activeTab === 'backtest' && (
            <Suspense fallback={renderLazyFallback('Loading Bankroll Backtest...')}>
              {loadingBootstrap && !datasetLoaded ? (
                renderLazyFallback('Loading OpenDota pro matches for backtesting...')
              ) : (
                <PolymarketBacktestView
                  matches={matches}
                  samples={samples}
                  heroes={heroes}
                  teams={teams}
                  hyperParams={hyperParams}
                  onSyncLatestMatches={syncLatestProMatchesOnly}
                />
              )}
            </Suspense>
          )}

          {activeTab === 'neural-net' && (
            <Suspense fallback={renderLazyFallback('Loading Model Lab...')}>
              {loadingBootstrap && !datasetLoaded ? (
                renderLazyFallback('Loading OpenDota training dataset...')
              ) : (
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
                  onTrain={() => void runTraining(samples, hyperParams)}
                />
              )}
            </Suspense>
          )}
        </main>
      </div>
    </div>
  );
}
