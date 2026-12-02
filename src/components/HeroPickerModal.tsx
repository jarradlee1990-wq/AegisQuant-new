import { Search, X } from 'lucide-react';
import { useMemo, useState } from 'react';
import type { HeroStat } from '../types/dota';
import { HeroAvatar } from './HeroAvatar';

interface HeroPickerModalProps {
  isOpen: boolean;
  sideLabel: string;
  slotLabel: string;
  heroes: HeroStat[];
  takenHeroIds: Set<number>;
  currentHeroId: number | null;
  onSelect: (heroId: number) => void;
  onClear: () => void;
  onClose: () => void;
}

const ATTR_FILTERS: Array<{ id: 'all_attrs' | 'str' | 'agi' | 'int' | 'all'; label: string }> = [
  { id: 'all_attrs', label: 'All Heroes' },
  { id: 'str', label: 'Strength' },
  { id: 'agi', label: 'Agility' },
  { id: 'int', label: 'Intelligence' },
  { id: 'all', label: 'Universal' },
];

export function HeroPickerModal({
  isOpen,
  sideLabel,
  slotLabel,
  heroes,
  takenHeroIds,
  currentHeroId,
  onSelect,
  onClear,
  onClose,
}: HeroPickerModalProps) {
  const [query, setQuery] = useState('');
  const [attr, setAttr] = useState<'all_attrs' | 'str' | 'agi' | 'int' | 'all'>('all_attrs');

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return heroes.filter((h) => {
      if (attr !== 'all_attrs' && h.primary_attr !== attr) return false;
      if (!q) return true;
      return (
        h.localized_name.toLowerCase().includes(q) ||
        h.roles.some((r) => r.toLowerCase().includes(q))
      );
    });
  }, [heroes, query, attr]);

  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={`Select hero for ${sideLabel} ${slotLabel}`}
    >
      <div
        className="w-full max-w-3xl max-h-[82vh] flex flex-col bg-[#111827] border border-slate-700 rounded-lg overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-4 px-5 py-4 border-b border-slate-800">
          <div>
            <h3 className="text-base font-semibold text-slate-100">
              Select Hero — {sideLabel} · {slotLabel}
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Pro win rates and draft priority from OpenDota hero statistics
            </p>
          </div>
          <div className="flex items-center gap-2">
            {currentHeroId && (
              <button
                type="button"
                onClick={() => {
                  onClear();
                  onClose();
                }}
                className="px-3 py-1.5 text-xs font-medium text-slate-300 bg-slate-800 hover:bg-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
              >
                Clear Slot
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close hero selector"
              className="p-2 text-slate-400 hover:text-slate-100 rounded-md hover:bg-slate-800 transition-colors"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="px-5 py-3 border-b border-slate-800 flex flex-col sm:flex-row sm:items-center gap-3">
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              autoFocus
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search hero name or role (e.g. Carry, Initiator)..."
              className="w-full pl-9 pr-3 py-2 text-sm bg-[#0B0F17] border border-slate-700 rounded-md text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-500"
            />
          </div>
          <div className="flex items-center gap-1 p-1 bg-[#0B0F17] border border-slate-800 rounded-md overflow-x-auto">
            {ATTR_FILTERS.map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setAttr(f.id)}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  attr === f.id
                    ? 'bg-slate-800 text-amber-400'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4 grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2">
          {filtered.map((hero) => {
            const isTakenByOther = takenHeroIds.has(hero.id) && hero.id !== currentHeroId;
            const isSelected = hero.id === currentHeroId;
            const proWr =
              hero.pro_pick > 0 ? ((hero.pro_win / hero.pro_pick) * 100).toFixed(1) : '50.0';

            return (
              <button
                key={hero.id}
                type="button"
                disabled={isTakenByOther}
                onClick={() => {
                  onSelect(hero.id);
                  onClose();
                }}
                className={`flex items-center gap-2.5 p-2 rounded-md border text-left transition-colors ${
                  isSelected
                    ? 'bg-amber-500/15 border-amber-500/60 text-slate-100'
                    : isTakenByOther
                    ? 'bg-slate-900/40 border-slate-800/50 text-slate-600 opacity-50 cursor-not-allowed'
                    : 'bg-[#0B0F17] border-slate-800 hover:border-slate-600 text-slate-200'
                }`}
              >
                <HeroAvatar hero={hero} size="sm" />
                <div className="min-w-0 flex-1">
                  <div className="text-xs font-medium truncate">{hero.localized_name}</div>
                  <div className="text-[11px] font-mono tabular-nums text-slate-400 mt-0.5">
                    {proWr}% · {hero.pro_pick}p
                  </div>
                </div>
              </button>
            );
          })}
          {filtered.length === 0 && (
            <div className="col-span-full py-12 text-center text-sm text-slate-400">
              No heroes match &ldquo;{query}&rdquo;.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
