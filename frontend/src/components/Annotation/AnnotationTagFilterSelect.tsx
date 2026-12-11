import { FC, useCallback, useMemo } from 'react';
import Select, { MultiValueGenericProps, OptionProps, components } from 'react-select';

import { omit, sortBy, uniq } from 'lodash';
import { useAppContext } from '../../core/useAppContext';
import { truncateInMiddle } from '../../core/utils';
import { SelectionConfig } from '../../types';
import {
  AnnotationIcon,
  CommentIcon,
  NoAnnotationIcon,
  UserIcon,
  WrongPredictionIcon,
} from '../Icons';

export interface TagFilterOption {
  sample: string;
  user?: string | undefined;
  label?: string | undefined;
  value: string;
}

interface AnnotationTagFilterSelectProps {
  availableLabels: string[];
}

function filterOptionValue(option: Omit<TagFilterOption, 'value'>) {
  const value = [option.sample, option.label || '', option.user || ''].join('|');
  return value;
}

/**
 * React select customizations
 **/

const OptionIcon: FC<{ option: TagFilterOption }> = ({ option }) => (
  <>
    {option.sample === 'untagged' && <NoAnnotationIcon className="me-1" />}
    {option.sample === 'not_by_me' && (
      <span>
        <AnnotationIcon className="me-1" />
        <NoAnnotationIcon className="me-1" />
      </span>
    )}
    {option.sample === 'tagged' && option.user === undefined && <AnnotationIcon className="me-1" />}
    {option.sample === 'tagged' && option.user !== undefined && <UserIcon className="me-1" />}
    {option.sample === 'commented' && <CommentIcon className="me-1" />}
    {option.sample === 'wrong' && <WrongPredictionIcon className="me-1" />}
  </>
);

const MultiValueLabel = ({ children, ...props }: MultiValueGenericProps<TagFilterOption>) => {
  return (
    <components.MultiValueLabel {...props}>
      <OptionIcon option={props.data} />
      {children}
    </components.MultiValueLabel>
  );
};
const Option = ({ children, ...props }: OptionProps<TagFilterOption>) => {
  return (
    <components.Option {...props}>
      <OptionIcon option={props.data} />
      {children}
    </components.Option>
  );
};

/**
 * Main component
 */
export const AnnotationTagFilterSelect: FC<AnnotationTagFilterSelectProps> = ({
  availableLabels,
}) => {
  // context data
  const {
    appContext: { selectionConfig, currentProject: project, activeModel, phase },
    setAppContext,
  } = useAppContext();

  // OPTIONS
  const tagFilterOptions: TagFilterOption[] = useMemo(() => {
    const samples =
      // all = no option selected so we remove it from options
      project?.next.sample
        .filter((s) => s !== 'all')
        .map((s) => ({ sample: s, label: undefined, user: undefined })) || [];
    const labels = availableLabels.map((l) => ({
      sample: 'tagged',
      label: l,
      user: undefined,
    }));
    const users =
      project?.users?.users.map((u) => ({
        sample: 'tagged',
        label: undefined,
        user: u,
      })) || [];
    return [...samples, ...labels, ...users].map((o) => ({
      ...o,
      value: filterOptionValue(o),
    }));
  }, [project?.next.sample, availableLabels, project?.users?.users]);
  // handle option coherence by disabling options depending on current selection Config
  const isTagFilterOptionDisabled = useCallback(
    (option: TagFilterOption) => {
      // "wrong predictions" requires an active model and only makes sense on train
      if (option.sample === 'wrong' && (!activeModel || phase !== 'train')) {
        return true;
      }
      // "wrong predictions" can be combined with labels (but not with users)
      const isLabel = option.sample === 'tagged' && option.label !== undefined;
      if (selectionConfig.sample === 'wrong' && isLabel) return false;
      if (
        option.sample === 'wrong' &&
        selectionConfig.sample === 'tagged' &&
        !selectionConfig.users?.length
      )
        return false;
      return selectionConfig.sample !== 'all' && selectionConfig.sample !== option.sample;
    },
    [selectionConfig.sample, selectionConfig.users, activeModel, phase],
  );

  const tagFilterSelectValue = useMemo(() => {
    // label and user options always belong to the "tagged" sample
    const selectedValues = [
      ...(selectionConfig.labels?.map((l) =>
        filterOptionValue({ sample: 'tagged', label: l, user: undefined }),
      ) || []),
      ...(selectionConfig.users?.map((u) =>
        filterOptionValue({ sample: 'tagged', label: undefined, user: u }),
      ) || []),
    ];
    // the sample itself is displayed alone or, for wrong predictions, next to the labels
    if (selectedValues.length === 0 || selectionConfig.sample === 'wrong')
      selectedValues.push(
        filterOptionValue({ sample: selectionConfig.sample, label: undefined, user: undefined }),
      );
    const values = tagFilterOptions.filter((o) => selectedValues.includes(o.value));
    return values;
  }, [tagFilterOptions, selectionConfig.sample, selectionConfig.labels, selectionConfig.users]);

  return (
    <Select
      className="react-select"
      isMulti
      isClearable
      options={tagFilterOptions}
      isOptionDisabled={isTagFilterOptionDisabled}
      value={tagFilterSelectValue}
      getOptionLabel={(o) =>
        truncateInMiddle(
          o.label !== undefined && o.sample === 'tagged'
            ? o.label
            : o.sample === 'tagged' && o.user !== undefined
              ? `by ${o.user}`
              : o.sample === 'not_by_me'
                ? 'not tagged by me'
                : o.sample === 'commented'
                  ? 'with comments'
                  : o.sample === 'wrong'
                    ? 'wrong predictions'
                    : o.sample || '',
          20,
        )
      }
      components={{
        MultiValueLabel,
        Option,
      }}
      onChange={(options) => {
        if (options !== null && options.length > 0) {
          // we transform list of options into one selectionConfig object
          const compactOptions: Pick<SelectionConfig, 'sample' | 'labels' | 'users'> = {
            sample: options.some((o) => o.sample === 'wrong') ? 'wrong' : options[0].sample,
            labels:
              sortBy(
                uniq(options.map((o) => o.label).filter((l): l is string => l !== undefined)),
              ) || undefined,
            users:
              sortBy(
                uniq(options.map((o) => o.user).filter((u): u is string => u !== undefined)),
              ) || undefined,
          };
          setAppContext((prev) => {
            return {
              ...prev,
              selectionConfig: {
                ...omit(prev.selectionConfig, ['sample', 'labels', 'users']),
                ...compactOptions,
              },
            };
          });
        }
        // if not option selected, selection is all
        else
          setAppContext((prev) => ({
            ...prev,
            selectionConfig: {
              ...omit(prev.selectionConfig, ['sample', 'labels', 'users']),
              sample: 'all',
            },
          }));
      }}
    />
  );
};
