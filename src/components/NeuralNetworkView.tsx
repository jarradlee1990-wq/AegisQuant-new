import { RefreshCw } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { FEATURE_DEFINITIONS } from '../ml/featureEngine';
import type {
  EpochMetrics,
  HyperParameters,
  ProMatchRecord,
  TrainedModelSummary,
} from '../types/dota';

interface NeuralNetworkViewProps {
  matches: ProMatchRecord[];
  datasetLimit: number;
  loadingDataset: boolean;
  onChangeDatasetLimit: (limit: number) => void;
  onRefreshMatches: () => void;
  lastUpdatedAt: number | null;
  lastNewMatchCount: number | null;
  hyperParams: HyperParameters;
  onChangeHyperParams: (next: HyperParameters) => void;
  isTraining: boolean;
  trainProgress: number;
  liveHistory: EpochMetrics[];
  modelSummary: TrainedModelSummary | null;
  onTrain: () => void;
}

const DATASET_SIZES = [500, 750, 1000, 1200];

const GROUP_COLORS: Record<string, string> = {
  'Team & H2H': '#f59e0b',
  'Hero Meta & Synergy': '#10b981',
  'Draft & Composition': '#a78bfa',
  'Player History': '#38bdf8',
};

export function NeuralNetworkView({
  matches,
  datasetLimit,
  loadingDataset,
  onChangeDatasetLimit,
  onRefreshMatches,
  lastUpdatedAt,
  lastNewMatchCount,
  hyperParams,
  onChangeHyperParams,
  isTraining,
  trainProgress,
  liveHistory,
  modelSummary,
  onTrain,
}: NeuralNetworkViewProps) {
  const uniqueTeams = new Set<number>();
  const uniquePlayers = new Set<number>();
  let oldestTime = Infinity;
  let newestTime = 0;

  for (const m of matches) {
    uniqueTeams.add(m.radiant_team_id);
    uniqueTeams.add(m.dire_team_id);
    if (m.start_time < oldestTime) oldestTime = m.start_time;
    if (m.start_time > newestTime) newestTime = m.start_time;
    for (const p of m.players) {
      if (p.account_id) uniquePlayers.add(p.account_id);
    }
  }

  const formatDate = (sec: number) =>
    sec > 0 && Number.isFinite(sec)
      ? new Date(sec * 1000).toLocaleDateString(undefined, {
          month: 'short',
          day: 'numeric',
          year: 'numeric',
        })
      : '—';

  const chartHistory = isTraining ? liveHistory : modelSummary?.history ?? [];

  const calibrationData = (modelSummary?.calibration ?? []).map((b) => ({
    bucket: b.bucketLabel,
    predicted: Number((b.meanPredicted * 100).toFixed(1)),
    actual: Number((b.actualWinRate * 100).toFixed(1)),
    count: b.count,
  }));

  const importanceData = (modelSummary?.featureImportances ?? []).map((item) => ({
    label: item.label,
    importance: Number(item.importance.toFixed(1)),
    group: item.group,
  }));

  return (
    <div className="space-y-6">
      {/* Dataset & Stacked Ensemble Configuration Panel */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <section className="xl:col-span-5 bg-[#111827] border border-slate-800 rounded-lg p-5 flex flex-col justify-between gap-5">
          <div>
            <div className="flex items-start justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold text-slate-100">
                  Chronological Pro Dataset (Zero-Leakage)
                </h2>
                {lastUpdatedAt && (
                  <p className="text-[11px] font-mono tabular-nums text-slate-500 mt-0.5">
                    Synced{' '}
                    {new Date(lastUpdatedAt).toLocaleTimeString(undefined, {
                      hour: '2-digit',
                      minute: '2-digit',
                    })}
                    {lastNewMatchCount !== null
                      ? lastNewMatchCount > 0
                        ? ` · +${lastNewMatchCount} new`
                        : ' · up to date'
                      : ''}
                  </p>
                )}
              </div>
              <button
                type="button"
                disabled={loadingDataset || isTraining}
                onClick={onRefreshMatches}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 border border-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${loadingDataset ? 'animate-spin' : ''}`} />
                <span>{loadingDataset ? 'Updating...' : 'Update Matches'}</span>
              </button>
            </div>
            <p className="text-xs text-slate-400 mt-2 leading-relaxed">
              Every team and player starts from a neutral 1200 Glicko prior (RD 220) with zero future rating seeding. The earliest {Math.round(hyperParams.burnInRatio * 100)}% warm-up rows are excluded from loss optimization.
            </p>

            <div className="mt-4">
              <div className="text-xs font-medium text-slate-300 mb-2">
                Recent Pro Matches Sample Size
              </div>
              <div className="flex items-center gap-1 p-1 bg-[#0B0F17] border border-slate-800 rounded-md">
                {DATASET_SIZES.map((sz) => (
                  <button
                    key={sz}
                    type="button"
                    disabled={loadingDataset || isTraining}
                    onClick={() => onChangeDatasetLimit(sz)}
                    className={`flex-1 px-3 py-1.5 text-xs font-mono font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                      datasetLimit === sz
                        ? 'bg-slate-800 text-amber-400'
                        : 'text-slate-400 hover:text-slate-200 disabled:opacity-50'
                    }`}
                  >
                    {sz} matches
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4 pt-4 border-t border-slate-800 font-mono tabular-nums">
            <div>
              <div className="text-[11px] text-slate-400">Loaded / Production Refit</div>
              <div className="text-lg font-semibold text-slate-100 mt-0.5">
                {loadingDataset
                  ? 'Syncing...'
                  : `${matches.length} / ${modelSummary?.productionTrainCount ?? '—'}`}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-400">Date Coverage</div>
              <div className="text-xs font-medium text-slate-200 mt-1.5">
                {formatDate(oldestTime)} – {formatDate(newestTime)}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-400">Pro Teams Tracked</div>
              <div className="text-base font-semibold text-slate-100 mt-0.5">{uniqueTeams.size}</div>
            </div>
            <div>
              <div className="text-[11px] text-slate-400">Pro Players Tracked</div>
              <div className="text-base font-semibold text-slate-100 mt-0.5">
                {uniquePlayers.size}
              </div>
            </div>
          </div>
        </section>

        <section className="xl:col-span-7 bg-[#111827] border border-slate-800 rounded-lg p-5 flex flex-col justify-between gap-5">
          <div>
            <div className="flex items-center justify-between gap-4">
              <div>
                <h2 className="text-base font-semibold text-slate-100">
                  Stacked 3-Family Post-Draft Ensemble
                </h2>
                <p className="text-xs text-slate-400 mt-1 font-mono tabular-nums">
                  {FEATURE_DEFINITIONS.length} features · L2 Logistic + GBDT ({hyperParams.gbdtTrees}×d{hyperParams.gbdtMaxDepth}) + Bagged Net (×{hyperParams.ensembleSize}) · {hyperParams.cvFolds}-Fold Expanding OOF CV
                </p>
              </div>
              <button
                type="button"
                disabled={isTraining || loadingDataset || matches.length < 20}
                onClick={onTrain}
                className="px-4 py-2 text-xs font-semibold text-slate-950 bg-amber-500 hover:bg-amber-400 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0"
              >
                {isTraining ? `Training (${trainProgress}%)` : 'Train Stacked Ensemble'}
              </button>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 mt-5">
              <label className="block">
                <span className="text-xs text-slate-400">GBDT Boosting Trees</span>
                <select
                  value={hyperParams.gbdtTrees}
                  disabled={isTraining}
                  onChange={(e) =>
                    onChangeHyperParams({ ...hyperParams, gbdtTrees: Number(e.target.value) })
                  }
                  className="mt-1.5 w-full px-3 py-2 text-sm font-mono bg-[#0B0F17] border border-slate-700 rounded-md text-slate-100 focus:outline-none focus:border-amber-500"
                >
                  {[20, 30, 40, 60].map((n) => (
                    <option key={n} value={n}>
                      {n} trees
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="text-xs text-slate-400">GBDT Max Depth</span>
                <select
                  value={hyperParams.gbdtMaxDepth}
                  disabled={isTraining}
                  onChange={(e) =>
                    onChangeHyperParams({ ...hyperParams, gbdtMaxDepth: Number(e.target.value) })
                  }
                  className="mt-1.5 w-full px-3 py-2 text-sm font-mono bg-[#0B0F17] border border-slate-700 rounded-md text-slate-100 focus:outline-none focus:border-amber-500"
                >
                  <option value={1}>Depth 1 (Stumps)</option>
                  <option value={2}>Depth 2 (Pairwise)</option>
                  <option value={3}>Depth 3 (3-Way)</option>
                </select>
              </label>

              <label className="block">
                <span className="text-xs text-slate-400">Bagged Residual Seeds</span>
                <select
                  value={hyperParams.ensembleSize}
                  disabled={isTraining}
                  onChange={(e) =>
                    onChangeHyperParams({ ...hyperParams, ensembleSize: Number(e.target.value) })
                  }
                  className="mt-1.5 w-full px-3 py-2 text-sm font-mono bg-[#0B0F17] border border-slate-700 rounded-md text-slate-100 focus:outline-none focus:border-amber-500"
                >
                  {[3, 5, 7].map((sz) => (
                    <option key={sz} value={sz}>
                      {sz} bagged nets
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="text-xs text-slate-400">Expanding CV Folds</span>
                <select
                  value={hyperParams.cvFolds}
                  disabled={isTraining}
                  onChange={(e) =>
                    onChangeHyperParams({ ...hyperParams, cvFolds: Number(e.target.value) })
                  }
                  className="mt-1.5 w-full px-3 py-2 text-sm font-mono bg-[#0B0F17] border border-slate-700 rounded-md text-slate-100 focus:outline-none focus:border-amber-500"
                >
                  {[3, 4, 5, 6].map((f) => (
                    <option key={f} value={f}>
                      {f} expanding folds
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="text-xs text-slate-400">L2 Regularization (λ)</span>
                <select
                  value={hyperParams.l2Lambda}
                  disabled={isTraining}
                  onChange={(e) =>
                    onChangeHyperParams({ ...hyperParams, l2Lambda: Number(e.target.value) })
                  }
                  className="mt-1.5 w-full px-3 py-2 text-sm font-mono bg-[#0B0F17] border border-slate-700 rounded-md text-slate-100 focus:outline-none focus:border-amber-500"
                >
                  {[0.04, 0.08, 0.12, 0.2, 0.35].map((l2) => (
                    <option key={l2} value={l2}>
                      λ = {l2}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="text-xs text-slate-400">Residual Net Epochs</span>
                <select
                  value={hyperParams.epochs}
                  disabled={isTraining}
                  onChange={(e) =>
                    onChangeHyperParams({ ...hyperParams, epochs: Number(e.target.value) })
                  }
                  className="mt-1.5 w-full px-3 py-2 text-sm font-mono bg-[#0B0F17] border border-slate-700 rounded-md text-slate-100 focus:outline-none focus:border-amber-500"
                >
                  {[40, 55, 75, 100].map((ep) => (
                    <option key={ep} value={ep}>
                      {ep} epochs
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </div>

          {isTraining && (
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs font-mono text-slate-400">
                <span>
                  Running {hyperParams.cvFolds}-fold expanding OOF CV + 100% production refit...
                </span>
                <span>{trainProgress}%</span>
              </div>
              <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden">
                <div
                  className="h-full bg-amber-500 transition-all duration-150"
                  style={{ width: `${trainProgress}%` }}
                />
              </div>
            </div>
          )}
        </section>
      </div>

      {/* 4-Column Nested Out-of-Fold Validation Metrics Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-[#111827] border border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-400">Nested OOF Accuracy</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-slate-100 mt-1">
            {modelSummary ? `${(modelSummary.finalValAcc * 100).toFixed(1)}%` : '—'}
          </div>
          <div className="text-xs text-slate-500 font-mono tabular-nums mt-1">
            {modelSummary
              ? `${modelSummary.oofCount} OOF maps · ${modelSummary.cvFolds} folds`
              : 'Awaiting training'}
          </div>
        </div>

        <div className="bg-[#111827] border border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-400">Nested OOF ROC-AUC</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-emerald-400 mt-1">
            {modelSummary ? modelSummary.rocAuc.toFixed(3) : '—'}
          </div>
          <div className="text-xs text-slate-500 font-mono tabular-nums mt-1">
            {modelSummary
              ? `${modelSummary.productionTrainCount} refit · ${modelSummary.burnInCount} burn-in`
              : '0.500 random · 1.000 ideal'}
          </div>
        </div>

        <div className="bg-[#111827] border border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-400">Calibrated OOF Log-Loss</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-slate-100 mt-1">
            {modelSummary ? modelSummary.finalValLoss.toFixed(4) : '—'}
          </div>
          <div className="text-xs text-slate-500 font-mono tabular-nums mt-1">
            {modelSummary
              ? `Raw ${modelSummary.rawValLoss.toFixed(4)} · T=${modelSummary.calibrationTemp.toFixed(2)} · b=${modelSummary.calibrationBias >= 0 ? '+' : ''}${modelSummary.calibrationBias.toFixed(2)}`
              : '—'}
          </div>
        </div>

        <div className="bg-[#111827] border border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-400">Nested OOF Brier Score</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-slate-100 mt-1">
            {modelSummary ? modelSummary.brierScore.toFixed(4) : '—'}
          </div>
          <div className="text-xs text-slate-500 font-mono tabular-nums mt-1">
            {modelSummary
              ? `Mix LR ${Math.round(modelSummary.stackWeights.logistic * 100)}% / Tree ${Math.round(modelSummary.stackWeights.gbdt * 100)}% / NN ${Math.round(modelSummary.stackWeights.neural * 100)}%`
              : 'Lower is better (0.250 coin flip)'}
          </div>
        </div>
      </div>

      {/* 3-Family Base Model vs Stacked Ensemble OOF Benchmark Table */}
      {modelSummary && modelSummary.baseModels.length > 0 && (
        <section className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Out-of-Fold Model Family Comparison & Simplex Stack Weights
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Evaluated strictly out-of-fold across {modelSummary.cvFolds} chronological expanding windows; final stack weights and temperature scaling are learned via leave-one-fold-out cross-validation before refitting on 100% of post-burn-in matches.
              </p>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] font-medium text-slate-400 bg-[#0E1420]">
                  <th className="py-2.5 px-5">Model Family</th>
                  <th className="py-2.5 px-4 text-right">OOF Log-Loss</th>
                  <th className="py-2.5 px-4 text-right">OOF Brier</th>
                  <th className="py-2.5 px-4 text-right">OOF Accuracy</th>
                  <th className="py-2.5 px-4 text-right">OOF ROC-AUC</th>
                  <th className="py-2.5 px-5 text-right">Stack Weight</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 text-xs font-mono tabular-nums">
                {modelSummary.baseModels.map((bm) => {
                  const isStacked = bm.key === 'stacked';
                  return (
                    <tr
                      key={bm.key}
                      className={isStacked ? 'bg-slate-800/45 font-semibold' : 'hover:bg-slate-800/20'}
                    >
                      <td
                        className={`py-2.5 px-5 font-sans ${
                          isStacked ? 'text-amber-300 font-semibold' : 'text-slate-200'
                        }`}
                      >
                        {bm.label}
                      </td>
                      <td className="py-2.5 px-4 text-right text-slate-100">
                        {bm.oofLogLoss.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-4 text-right text-slate-200">
                        {bm.oofBrier.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-4 text-right text-emerald-400">
                        {(bm.oofAcc * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-4 text-right text-slate-200">
                        {bm.oofRocAuc.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-5 text-right text-amber-400">
                        {isStacked ? '100.0%' : `${(bm.stackWeight * 100).toFixed(1)}%`}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Training Curves & Calibration Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-7 bg-[#111827] border border-slate-800 rounded-lg p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Bagged Residual Net — In-Bag vs Out-of-Bag (OOB) Loss
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Each bootstrap member early-stops strictly on its own ~36.8% Out-of-Bag rows without ever touching future holdout folds
              </p>
            </div>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartHistory} margin={{ top: 6, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis
                  dataKey="epoch"
                  stroke="#64748b"
                  tick={{ fontSize: 11, fontFamily: 'JetBrains Mono' }}
                />
                <YAxis
                  stroke="#64748b"
                  domain={['auto', 'auto']}
                  tick={{ fontSize: 11, fontFamily: 'JetBrains Mono' }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b0f17',
                    borderColor: '#334155',
                    fontSize: '12px',
                    fontFamily: 'JetBrains Mono',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Line
                  type="monotone"
                  dataKey="trainLoss"
                  name="In-Bag Train Loss"
                  stroke="#38bdf8"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="valLoss"
                  name="Out-of-Bag (OOB) Loss"
                  stroke="#f59e0b"
                  strokeWidth={2}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="lg:col-span-5 bg-[#111827] border border-slate-800 rounded-lg p-5">
          <div className="mb-4">
            <h3 className="text-sm font-semibold text-slate-100">Nested OOF Probability Calibration</h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Predicted Radiant win probability vs realized win rate across all {modelSummary?.oofCount ?? 0} out-of-fold matches
            </p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={calibrationData} margin={{ top: 6, right: 12, left: -16, bottom: 0 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis
                  dataKey="bucket"
                  stroke="#64748b"
                  tick={{ fontSize: 11, fontFamily: 'JetBrains Mono' }}
                />
                <YAxis
                  stroke="#64748b"
                  domain={[0, 100]}
                  unit="%"
                  tick={{ fontSize: 11, fontFamily: 'JetBrains Mono' }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b0f17',
                    borderColor: '#334155',
                    fontSize: '12px',
                    fontFamily: 'JetBrains Mono',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="predicted" name="Predicted %" fill="#64748b" radius={[3, 3, 0, 0]} />
                <Bar dataKey="actual" name="Actual Win %" fill="#10b981" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Feature Importance Chart & Engineered Feature Dictionary */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-7 bg-[#111827] border border-slate-800 rounded-lg p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Stacked Ensemble Feature Sensitivity ({FEATURE_DEFINITIONS.length} Inputs)
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Finite-difference sensitivity |Δlogit / Δx| across Logistic, GBDT, and Residual Net on OOF matches
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-400">
              <span className="text-amber-400">Team & H2H</span>
              <span className="text-emerald-400">Hero & Counters</span>
              <span className="text-violet-400">Draft & Comp</span>
              <span className="text-sky-400">Player Alpha</span>
            </div>
          </div>
          <div className="h-[460px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={importanceData}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 20, bottom: 4 }}
              >
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" horizontal={false} />
                <XAxis
                  type="number"
                  domain={[0, 100]}
                  stroke="#64748b"
                  tick={{ fontSize: 11, fontFamily: 'JetBrains Mono' }}
                />
                <YAxis
                  type="category"
                  dataKey="label"
                  width={165}
                  stroke="#94a3b8"
                  tick={{ fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b0f17',
                    borderColor: '#334155',
                    fontSize: '12px',
                    fontFamily: 'JetBrains Mono',
                  }}
                />
                <Bar dataKey="importance" name="Relative Influence" radius={[0, 3, 3, 0]}>
                  {importanceData.map((entry, idx) => (
                    <Cell key={idx} fill={GROUP_COLORS[entry.group] ?? '#94a3b8'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="lg:col-span-5 bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-800">
            <h3 className="text-sm font-semibold text-slate-100">
              {FEATURE_DEFINITIONS.length}-Feature Post-Draft Input Specification
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Zero future leakage · All continuous inputs Z-score standardized inside each training fold
            </p>
          </div>
          <div className="max-h-[460px] overflow-y-auto divide-y divide-slate-800/70">
            {FEATURE_DEFINITIONS.map((def, idx) => (
              <div key={def.key} className="px-5 py-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-200">
                    {String(idx + 1).padStart(2, '0')}. {def.label}
                  </span>
                  <span className="text-[11px] text-slate-400">{def.group}</span>
                </div>
                <p className="text-xs text-slate-400 mt-1 leading-relaxed">{def.description}</p>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
