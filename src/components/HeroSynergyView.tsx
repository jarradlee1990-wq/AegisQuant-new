import { Search } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { getHeroSynergyReport, type SeasonKnowledgeBase } from '../ml/featureEngine';
import { fetchHeroMatchups } from '../services/openDotaClient';
import type { HeroMatchupEntry, HeroStat } from '../types/dota';
import { HeroAvatar } from './HeroAvatar';

interface HeroSynergyViewProps {
  heroes: HeroStat[];
  kb: SeasonKnowledgeBase | null;
}

export function HeroSynergyView({ heroes, kb }: HeroSynergyViewProps) {
  const [selectedHeroId, setSelectedHeroId] = useState<number>(() => {
    const sorted = [...heroes].sort((a, b) => b.pro_pick - a.pro_pick);
    return sorted[0]?.id ?? 1;
  });
  const [search, setSearch] = useState('');
  const [attrFilter, setAttrFilter] = useState<'all_attrs' | 'str' | 'agi' | 'int' | 'all'>('all_attrs');
  const [liveMatchups, setLiveMatchups] = useState<HeroMatchupEntry[] | undefined>(undefined);
  const [loadingMatchups, setLoadingMatchups] = useState(false);

  useEffect(() => {
    if (!selectedHeroId && heroes.length > 0) {
      setSelectedHeroId(heroes[0].id);
    }
  }, [heroes, selectedHeroId]);

  useEffect(() => {
    if (!selectedHeroId) return;
    let cancelled = false;
    setLoadingMatchups(true);
    fetchHeroMatchups(selectedHeroId)
      .then((data) => {
        if (!cancelled) setLiveMatchups(data);
      })
      .catch(() => {
        if (!cancelled) setLiveMatchups(undefined);
      })
      .finally(() => {
        if (!cancelled) setLoadingMatchups(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedHeroId]);

  const filteredHeroes = useMemo(() => {
    const q = search.trim().toLowerCase();
    return [...heroes]
      .filter((h) => {
        if (attrFilter !== 'all_attrs' && h.primary_attr !== attrFilter) return false;
        if (!q) return true;
        return h.localized_name.toLowerCase().includes(q);
      })
      .sort((a, b) => b.pro_pick + b.pro_ban - (a.pro_pick + a.pro_ban));
  }, [heroes, search, attrFilter]);

  const selectedHero = useMemo(
    () => heroes.find((h) => h.id === selectedHeroId),
    [heroes, selectedHeroId]
  );

  const report = useMemo(() => {
    if (!kb || !selectedHeroId) return null;
    return getHeroSynergyReport(selectedHeroId, kb, liveMatchups);
  }, [kb, selectedHeroId, liveMatchups]);

  if (!kb) {
    return (
      <div className="p-8 text-sm text-slate-400">
        Loading OpenDota professional match matrix to compute hero synergy and counter tables...
      </div>
    );
  }

  const proWinRate =
    selectedHero && selectedHero.pro_pick > 0
      ? ((selectedHero.pro_win / selectedHero.pro_pick) * 100).toFixed(1)
      : '50.0';

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left Hero Selector Column */}
      <div className="lg:col-span-4 bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
        <div className="p-4 border-b border-slate-800 space-y-3">
          <div className="relative">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter heroes by name..."
              className="w-full pl-9 pr-3 py-2 text-sm bg-[#0B0F17] border border-slate-700 rounded-md text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-500"
            />
          </div>
          <div className="flex items-center gap-1 p-1 bg-[#0B0F17] border border-slate-800 rounded-md overflow-x-auto">
            {[
              { id: 'all_attrs', label: 'All' },
              { id: 'str', label: 'STR' },
              { id: 'agi', label: 'AGI' },
              { id: 'int', label: 'INT' },
              { id: 'all', label: 'UNI' },
            ].map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setAttrFilter(item.id as typeof attrFilter)}
                className={`flex-1 px-2 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  attrFilter === item.id
                    ? 'bg-slate-800 text-amber-400'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>

        <div className="max-h-[620px] overflow-y-auto divide-y divide-slate-800/70">
          {filteredHeroes.map((hero) => {
            const wr = hero.pro_pick > 0 ? (hero.pro_win / hero.pro_pick) * 100 : 50;
            const active = hero.id === selectedHeroId;
            return (
              <button
                key={hero.id}
                type="button"
                onClick={() => setSelectedHeroId(hero.id)}
                className={`w-full flex items-center justify-between gap-3 px-4 py-2.5 text-left transition-colors ${
                  active ? 'bg-slate-800/90 text-slate-100' : 'hover:bg-slate-800/40 text-slate-300'
                }`}
              >
                <div className="flex items-center gap-3 min-w-0">
                  <HeroAvatar hero={hero} size="sm" />
                  <div className="min-w-0">
                    <div className="text-sm font-medium truncate">{hero.localized_name}</div>
                    <div className="text-xs text-slate-400 truncate">
                      {hero.roles.slice(0, 3).join(' · ')}
                    </div>
                  </div>
                </div>
                <div className="text-right font-mono tabular-nums shrink-0">
                  <div className={`text-xs font-semibold ${wr >= 51 ? 'text-emerald-400' : wr <= 48 ? 'text-red-400' : 'text-slate-200'}`}>
                    {wr.toFixed(1)}%
                  </div>
                  <div className="text-[11px] text-slate-500">{hero.pro_pick} picks</div>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Right Synergy & Counter Matrix Detail */}
      <div className="lg:col-span-8 space-y-6">
        {selectedHero && (
          <div className="bg-[#111827] border border-slate-800 rounded-lg p-5">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div className="flex items-center gap-4">
                <HeroAvatar hero={selectedHero} size="lg" />
                <div>
                  <h2 className="text-xl font-bold text-slate-100">{selectedHero.localized_name}</h2>
                  <p className="text-xs text-slate-400 mt-1">
                    {selectedHero.attack_type} · {selectedHero.primary_attr.toUpperCase()} ·{' '}
                    {selectedHero.roles.join(' / ')}
                  </p>
                </div>
              </div>
              <div className="grid grid-cols-3 gap-6 font-mono tabular-nums text-right">
                <div>
                  <div className="text-[11px] text-slate-400">Pro Win Rate</div>
                  <div className="text-lg font-semibold text-slate-100">{proWinRate}%</div>
                </div>
                <div>
                  <div className="text-[11px] text-slate-400">Pro Picks</div>
                  <div className="text-lg font-semibold text-slate-100">{selectedHero.pro_pick}</div>
                </div>
                <div>
                  <div className="text-[11px] text-slate-400">Pro Bans</div>
                  <div className="text-lg font-semibold text-slate-100">{selectedHero.pro_ban}</div>
                </div>
              </div>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* Best Ally Synergies */}
          <section className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">Strongest Ally Synergies</h3>
              <span className="text-xs text-slate-400">Pro season co-picks</span>
            </div>
            <div className="divide-y divide-slate-800/70">
              {report && report.bestAllies.length > 0 ? (
                report.bestAllies.map((row) => (
                  <div
                    key={row.hero.id}
                    className="px-4 py-2.5 flex items-center justify-between gap-3 hover:bg-slate-800/30"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <HeroAvatar hero={row.hero} size="sm" />
                      <div className="min-w-0">
                        <div className="text-sm text-slate-200 truncate">{row.hero.localized_name}</div>
                        <div className="text-xs text-slate-500 font-mono tabular-nums">
                          {row.games} pro games together
                        </div>
                      </div>
                    </div>
                    <div className="text-right font-mono tabular-nums shrink-0">
                      <div className="text-xs font-semibold text-emerald-400">
                        +{(row.synergyDelta * 100).toFixed(1)}% Δ
                      </div>
                      <div className="text-[11px] text-slate-400">
                        {(row.winRate * 100).toFixed(1)}% WR
                      </div>
                    </div>
                  </div>
                ))
              ) : (
                <div className="p-6 text-xs text-slate-400">
                  Insufficient paired pro matches in current dataset window. Increase dataset size in Neural Network view for broader coverage.
                </div>
              )}
            </div>
          </section>

          {/* Weakest Ally Synergies */}
          <section className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">Weakest Ally Pairings</h3>
              <span className="text-xs text-slate-400">Anti-synergy delta</span>
            </div>
            <div className="divide-y divide-slate-800/70">
              {report && report.worstAllies.length > 0 ? (
                report.worstAllies.map((row) => (
                  <div
                    key={row.hero.id}
                    className="px-4 py-2.5 flex items-center justify-between gap-3 hover:bg-slate-800/30"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <HeroAvatar hero={row.hero} size="sm" />
                      <div className="min-w-0">
                        <div className="text-sm text-slate-200 truncate">{row.hero.localized_name}</div>
                        <div className="text-xs text-slate-500 font-mono tabular-nums">
                          {row.games} pro games together
                        </div>
                      </div>
                    </div>
                    <div className="text-right font-mono tabular-nums shrink-0">
                      <div className="text-xs font-semibold text-red-400">
                        {(row.synergyDelta * 100).toFixed(1)}% Δ
                      </div>
                      <div className="text-[11px] text-slate-400">
                        {(row.winRate * 100).toFixed(1)}% WR
                      </div>
                    </div>
                  </div>
                ))
              ) : (
                <div className="p-6 text-xs text-slate-400">
                  Not enough co-picked pro games yet for this hero.
                </div>
              )}
            </div>
          </section>

          {/* Best Enemy Matchups */}
          <section className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">Favorable Enemy Matchups</h3>
              <span className="text-xs text-slate-400">
                {loadingMatchups ? 'Syncing OpenDota...' : 'OpenDota + Pro dataset'}
              </span>
            </div>
            <div className="divide-y divide-slate-800/70">
              {report?.bestMatchups.map((row) => (
                <div
                  key={row.hero.id}
                  className="px-4 py-2.5 flex items-center justify-between gap-3 hover:bg-slate-800/30"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <HeroAvatar hero={row.hero} size="sm" />
                    <div className="min-w-0">
                      <div className="text-sm text-slate-200 truncate">vs {row.hero.localized_name}</div>
                      <div className="text-xs text-slate-500 font-mono tabular-nums">
                        {row.games} matchups
                      </div>
                    </div>
                  </div>
                  <div className="text-right font-mono tabular-nums shrink-0">
                    <div className="text-xs font-semibold text-emerald-400">
                      +{(row.advantageDelta * 100).toFixed(1)}% adv
                    </div>
                    <div className="text-[11px] text-slate-400">
                      {(row.winRate * 100).toFixed(1)}% WR
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </section>

          {/* Hardest Enemy Counters */}
          <section className="bg-[#111827] border border-slate-800 rounded-lg overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">Hardest Enemy Counters</h3>
              <span className="text-xs text-slate-400">Win rate deficit vs baseline</span>
            </div>
            <div className="divide-y divide-slate-800/70">
              {report?.hardestCounters.map((row) => (
                <div
                  key={row.hero.id}
                  className="px-4 py-2.5 flex items-center justify-between gap-3 hover:bg-slate-800/30"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <HeroAvatar hero={row.hero} size="sm" />
                    <div className="min-w-0">
                      <div className="text-sm text-slate-200 truncate">vs {row.hero.localized_name}</div>
                      <div className="text-xs text-slate-500 font-mono tabular-nums">
                        {row.games} matchups
                      </div>
                    </div>
                  </div>
                  <div className="text-right font-mono tabular-nums shrink-0">
                    <div className="text-xs font-semibold text-red-400">
                      {(row.advantageDelta * 100).toFixed(1)}% adv
                    </div>
                    <div className="text-[11px] text-slate-400">
                      {(row.winRate * 100).toFixed(1)}% WR
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
