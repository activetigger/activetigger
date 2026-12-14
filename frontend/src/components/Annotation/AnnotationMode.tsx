import classNames from 'classnames';
import { ChangeEvent, Dispatch, FC, SetStateAction, useEffect, useMemo, useState } from 'react';
import { FaMapMarkedAlt } from 'react-icons/fa';
import { GiTigerHead } from 'react-icons/gi';
import { HiOutlineQuestionMarkCircle } from 'react-icons/hi';
import { LuMaximize, LuMessageSquare, LuRefreshCw, LuX } from 'react-icons/lu';
import { MdDisplaySettings } from 'react-icons/md';
import Select from 'react-select';
import { Tooltip } from 'react-tooltip';

import { keys, sortBy } from 'lodash';
import { useDebounceValue } from 'usehooks-ts';
import { useGetQuickModel, useStatistics } from '../../core/api';
import { useAppContext } from '../../core/useAppContext';
import { isValidRegex } from '../../core/utils';
import type { PromptsProjectStateModel } from '../../types';
import { AnnotationTagFilterSelect } from './AnnotationTagFilterSelect';

interface AnnotationModeFormProps {
  fetchNextElement: () => void;
  setActiveMenu: Dispatch<SetStateAction<boolean>>;
  setShowDisplayViz: Dispatch<SetStateAction<boolean>>;
  setShowDisplayConfig: Dispatch<SetStateAction<boolean>>;
  setShowFocusMode: Dispatch<SetStateAction<boolean>>;
  setShowPromptsModal?: Dispatch<SetStateAction<boolean>>;
  nSample: number | null;
  statistics: ReturnType<typeof useStatistics>['statistics'];
}

function optionValue(option: Record<string, string | undefined>) {
  const value = sortBy(keys(option))
    .map((k) => option[k])
    .join('|');
  return value;
}

// define the component to configure selection mode
export const AnnotationModeForm: FC<AnnotationModeFormProps> = ({
  fetchNextElement,
  setActiveMenu,
  setShowDisplayViz,
  setShowDisplayConfig,
  setShowFocusMode,
  setShowPromptsModal,
  nSample,
  statistics,
}) => {
  const {
    appContext: {
      currentScheme,
      selectionConfig,
      currentProject: project,
      activeModel,
      phase,
      currentProjection,
      developmentMode,
    },
    setAppContext,
  } = useAppContext();

  // API call to get the current model & refetch
  // TODO : MODEL SELECTION TO CHANGE
  const name = null;
  const { currentModel } = useGetQuickModel(
    project ? project.params.project_slug : null,
    name,
    project,
  );

  const [availableLabels, setAvailableLabels] = useState<string[]>([]);

  const [filterDebounced, setFilter] = useDebounceValue(selectionConfig.filter, 500);
  useEffect(() => {
    setAppContext((prev) => ({
      ...prev,
      selectionConfig: { ...prev.selectionConfig, filter: filterDebounced },
    }));
  }, [filterDebounced, setAppContext]);
  const [filterInput, setFilterInput] = useState(selectionConfig.filter ?? '');
  const filterInvalid =
    !!filterDebounced && !filterDebounced.startsWith('ID=') && !isValidRegex(filterDebounced);

  const statisticsDataset = useMemo(() => {
    if (phase === 'train') return `${statistics?.train_annotated_n}/${statistics?.train_set_n}`;
    if (phase === 'valid') return `${statistics?.valid_annotated_n}/${statistics?.valid_set_n}`;
    if (phase === 'test') return `${statistics?.test_annotated_n}/${statistics?.test_set_n}`;
    return '';
  }, [phase, statistics]);

  // keep availableLabels up to date
  useEffect(() => {
    // case where the quick model is dichotomize on a specific label
    if (currentModel && currentModel.params && currentModel.params['dichotomize']) {
      setAvailableLabels([
        currentModel.params['dichotomize'] as string,
        'not-' + currentModel.params['dichotomize'],
      ]);
    } else if (currentScheme && project?.schemes.available[currentScheme])
      setAvailableLabels(project.schemes.available[currentScheme].labels);
    else setAvailableLabels([]);
  }, [currentModel, setAvailableLabels, currentScheme, project?.schemes.available]);

  // change dataset : there should be a navigation to reset element id
  const changeDataSet = (e: ChangeEvent<HTMLSelectElement>) => {
    setAppContext((prev) => ({
      ...prev,
      phase: e.target.value,
    }));
  };

  const isValid = project?.params.valid;
  const isTest = project?.params.test;

  const selectionModeOptions: { mode: string; label_prob?: string; value: string }[] =
    useMemo(() => {
      const modes = (
        (phase === 'train' && activeModel
          ? project?.next.methods.filter((m) => m !== 'maxprob')
          : project?.next.methods_min) || []
      ).map((mode) => ({ mode, label_prob: undefined }));
      // Prompt selection doesn't need an active model — surface it whenever
      // the backend exposes it (embedding feature + saved prompt), but only
      // in experimental (development) mode.
      if (
        developmentMode &&
        (project?.next.methods || []).includes('prompt') &&
        !modes.some((m) => m.mode === 'prompt')
      ) {
        modes.push({ mode: 'prompt', label_prob: undefined });
      }
      const probLabels =
        phase === 'train' && activeModel
          ? availableLabels
              .filter((l) => !activeModel.labels_excluded.includes(l))
              .flatMap((l) => [
                {
                  mode: 'maxprob',
                  label_prob: l,
                },
                {
                  mode: 'active',
                  label_prob: l,
                },
              ])
          : [];
      return [...modes, ...probLabels].map((o) => ({ ...o, value: optionValue(o) }));
    }, [
      phase,
      activeModel,
      project?.next.methods,
      project?.next.methods_min,
      availableLabels,
      developmentMode,
    ]);

  // reset selection mode to "random" when the active model is deactivated
  // and the current mode requires a model (e.g. maxprob, active).
  // "prompt" is model-independent, so it survives deactivation.
  useEffect(() => {
    if (!activeModel && !['fixed', 'random', 'prompt'].includes(selectionConfig.mode)) {
      const availableModes = project?.next.methods_min || [];
      if (!availableModes.includes(selectionConfig.mode)) {
        setAppContext((prev) => ({
          ...prev,
          selectionConfig: {
            ...prev.selectionConfig,
            mode: 'random',
            label_prob: undefined,
          },
        }));
      }
    }
  }, [activeModel, selectionConfig.mode, project?.next.methods_min, setAppContext]);

  // If the user turns experimental mode off while "prompt" is the active
  // selection mode, fall back to "random" — otherwise the dropdown shows an
  // orphaned value that is no longer in its options list.
  useEffect(() => {
    if (!developmentMode && selectionConfig.mode === 'prompt') {
      setAppContext((prev) => ({
        ...prev,
        selectionConfig: {
          ...prev.selectionConfig,
          mode: 'random',
          prompt_id: undefined,
          similarity_range: undefined,
          label_prob: undefined,
        },
      }));
    }
  }, [developmentMode, selectionConfig.mode, setAppContext]);

  // in prompt mode, default to the first available prompt (also when the selected one was deleted)
  const promptIds = (
    (project as unknown as { prompts?: PromptsProjectStateModel | null } | undefined)?.prompts
      ?.available ?? []
  )
    .map((p) => p.prompt_id)
    .join('|');
  useEffect(() => {
    if (selectionConfig.mode !== 'prompt' || promptIds === '') return;
    const ids = promptIds.split('|');
    if (selectionConfig.prompt_id && ids.includes(selectionConfig.prompt_id)) return;
    setAppContext((prev) => ({
      ...prev,
      selectionConfig: { ...prev.selectionConfig, prompt_id: ids[0] },
    }));
  }, [selectionConfig.mode, selectionConfig.prompt_id, promptIds, setAppContext]);

  // "wrong predictions" sample requires an active model on the train phase;
  // reset it to "all" when those conditions no longer hold.
  useEffect(() => {
    if (selectionConfig.sample === 'wrong' && (!activeModel || phase !== 'train')) {
      setAppContext((prev) => ({
        ...prev,
        selectionConfig: { ...prev.selectionConfig, sample: 'all' },
      }));
    }
  }, [activeModel, phase, selectionConfig.sample, setAppContext]);

  return (
    <form className="annotation-mode">
      {/* left container: main selectors */}
      <div>
        {/* PHASE - DATASET */}
        <div className="at-input-group">
          <label className=" small-gray">Dataset</label>
          <select
            value={phase}
            onChange={(e) => {
              changeDataSet(e);
            }}
          >
            <option value="train">train</option>
            {isValid && <option value="valid">validation</option>}
            {isTest && <option value="test">test</option>}
          </select>
        </div>
        {/* Active Mode */}
        {phase === 'train' && (
          <div className="at-input-group">
            <label className=" small-gray">Active mode</label>
            <div>
              <button
                className="button active-mode-button"
                type="button"
                onClick={() => setActiveMenu((prev) => !prev)}
              >
                <GiTigerHead
                  size={30}
                  className="activelearning"
                  style={{ color: activeModel ? 'green' : 'grey', cursor: 'pointer' }}
                  title="Active learning"
                />
                <span className="text-muted">{activeModel ? activeModel.value : 'inactive'}</span>{' '}
              </button>
            </div>
          </div>
        )}

        <div className="at-input-group">
          <label className="small-gray">Selection method</label>
          <Select
            className="react-select"
            options={selectionModeOptions}
            value={selectionModeOptions.find(
              (o) =>
                o.value ===
                optionValue({
                  mode: selectionConfig.mode,
                  label_prob: selectionConfig.label_prob,
                }),
            )}
            getOptionLabel={(o) =>
              o.mode === 'maxprob' && o.label_prob
                ? `max ${o.label_prob}`
                : o.mode === 'active' && o.label_prob
                  ? `active ${o.label_prob}`
                  : o.mode === 'prompt'
                    ? 'prompt (embedding)'
                    : o.mode
            }
            onChange={(option) => {
              if (option !== null) {
                setAppContext((prev) => ({
                  ...prev,
                  selectionConfig: {
                    ...prev.selectionConfig,
                    mode: option.mode,
                    label_prob: option.label_prob,
                    // Clear prompt_id when leaving prompt mode.
                    prompt_id:
                      option.mode === 'prompt' ? prev.selectionConfig.prompt_id : undefined,
                  },
                }));
              }
            }}
          />
        </div>

        {setShowPromptsModal && developmentMode && (
          <div className="at-input-group">
            <label className="small-gray">Prompts</label>
            <div className="d-flex align-items-center gap-2">
              <button
                type="button"
                className="button"
                onClick={() => setShowPromptsModal(true)}
                title="Manage prompts for embedding-based selection (experimental)"
              >
                <LuMessageSquare
                  size={28}
                  style={{
                    color: selectionConfig.prompt_id ? 'green' : 'grey',
                    cursor: 'pointer',
                  }}
                />
              </button>
              {selectionConfig.mode === 'prompt' &&
                (() => {
                  const promptsState = (
                    project as unknown as { prompts?: PromptsProjectStateModel | null } | undefined
                  )?.prompts;
                  const available = promptsState?.available ?? [];
                  if (available.length === 0) {
                    return <small className="text-muted">No prompts — click to add one</small>;
                  }
                  return (
                    <select
                      className="form-select form-select-sm"
                      style={{ maxWidth: '220px' }}
                      value={selectionConfig.prompt_id ?? ''}
                      onChange={(e) =>
                        setAppContext((prev) => ({
                          ...prev,
                          selectionConfig: {
                            ...prev.selectionConfig,
                            prompt_id: e.target.value || undefined,
                          },
                        }))
                      }
                    >
                      {available.map((p) => (
                        <option key={p.prompt_id} value={p.prompt_id}>
                          {p.text.length > 40 ? p.text.slice(0, 40) + '…' : p.text}
                        </option>
                      ))}
                    </select>
                  );
                })()}
            </div>
          </div>
        )}
        {selectionConfig.mode === 'prompt' && selectionConfig.prompt_id && (
          <div className="at-input-group">
            <label className="small-gray">
              Max similarity: {(selectionConfig.similarity_range?.[1] ?? 1).toFixed(2)}
            </label>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={selectionConfig.similarity_range?.[1] ?? 1}
              onChange={(e) => {
                const hi = Number(e.target.value);
                setAppContext((prev) => ({
                  ...prev,
                  selectionConfig: {
                    ...prev.selectionConfig,
                    similarity_range: hi >= 1 ? undefined : [0, hi],
                  },
                }));
              }}
              style={{ minWidth: 220 }}
              title="Filter prompt selection to elements with similarity at most this value"
            />
          </div>
        )}
      </div>
      {/* CONTENT */}
      <div>
        <div className="at-input-group">
          <label className=" small-gray">Filter by Tag/Users</label>
          <AnnotationTagFilterSelect availableLabels={availableLabels} />
        </div>

        {
          // input validated on deselect
        }
        {project?.params?.kind !== 'image' && (
          <div className="at-input-group">
            <label htmlFor="select_regex" className=" small-gray">
              Filter by content
              <HiOutlineQuestionMarkCircle id="regex-tooltip" />
            </label>
            <div className="at-clearable-input">
              <input
                className={classNames('searchhelp', filterInvalid ? 'is-invalid' : '')}
                type="text"
                id="select_regex"
                placeholder="Enter a regex"
                value={filterInput}
                onChange={(e) => {
                  setFilterInput(e.target.value);
                  setFilter(e.target.value);
                }}
              />
              {filterInput && (
                <button
                  type="button"
                  className="at-clearable-input-clear"
                  title="Clear filter"
                  aria-label="Clear filter"
                  onClick={() => {
                    setFilterInput('');
                    setFilter('');
                    setFilter.flush();
                  }}
                >
                  <LuX />
                </button>
              )}
            </div>
            {filterInvalid && <div className="invalid-feedback d-block">Regex not valid</div>}
            <Tooltip anchorSelect="#regex-tooltip">
              e.g. regex use (?i) for case-insensitive. Use CONTEXT= or QUERY= for specific
              requests, ID= to search by id (e.g. ID=abc, ID=abc*, ID=a1,b2)
            </Tooltip>
          </div>
        )}
        {/*
         * Image projects (experimental): regex input is hidden above, and
         * UMAP click-to-select reuses the existing projection explorer
         * rendered below (ProjectionExplorer branches on kind to show an
         * image preview instead of the text snippet). No parallel selection
         * panel is needed — see docs/image-projects-strategy.md.
         */}
        {currentProjection && (
          <div>
            {/* LOCK on UMAP */}

            <div className="at-input-group">
              <label className=" small-gray">Filter by Projection</label>
              <div>
                <button
                  className="button"
                  type="button"
                  onClick={() => setShowDisplayViz((p) => !p)}
                >
                  <FaMapMarkedAlt
                    size={30}
                    style={{
                      color: selectionConfig.frameSelection ? 'green' : 'grey',
                      cursor: 'pointer',
                    }}
                    title="Map frame selection"
                    id="map-icon"
                  />
                </button>
                <span className="badge info">
                  {selectionConfig.frameSelection ? 'active' : 'inactive'}
                </span>
              </div>
            </div>
          </div>
        )}
      </div>
      <div className="flex-grow-1 align-items-center">
        <small className="d-flex text-muted text-end flex-column justify-content-between flex-grow-1">
          {statistics ? (
            <>
              <span>Annotated:&nbsp;{statisticsDataset}</span>
              <span>Selection:&nbsp;{nSample || 'na'}</span>
            </>
          ) : (
            'na'
          )}
        </small>

        <button
          type="button"
          className="btn-primary-action"
          onClick={() => {
            fetchNextElement();
          }}
          title="Get next element with the selection mode"
        >
          <LuRefreshCw size={20} />
          <Tooltip anchorSelect=".getelement" place="top">
            Get next element with the selection mode
          </Tooltip>
        </button>

        <button
          type="button"
          className="btn-secondary-action"
          onClick={() => {
            setShowFocusMode(true);
          }}
          title="Focus mode: annotate in a distraction-free fullscreen view"
        >
          <LuMaximize size={20} />
        </button>

        <button
          type="button"
          className="btn-secondary-action"
          onClick={() => {
            setShowDisplayConfig((p) => !p);
          }}
          title="Display config menu"
        >
          <MdDisplaySettings size={20} />
        </button>
      </div>
    </form>
  );
};
