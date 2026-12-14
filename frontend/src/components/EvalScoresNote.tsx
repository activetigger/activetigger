import { FC } from 'react';
import { MLStatisticsModel } from '../types';

export type EvaluationMode = 'validation' | 'test';

// number of elements the scores were computed on (0 if unknown)
const scoredCount = (scores?: MLStatisticsModel | null): number =>
  (scores?.confusion_matrix || []).flat().reduce((a, b) => a + b, 0);

interface EvalScoresNoteProps {
  dataset: 'valid' | 'test';
  scores?: MLStatisticsModel | null;
  annotatedN?: number | null;
  checkCount?: boolean;
}

/**
 * Reminder that eval scores are not refreshed when annotations change
 */
export const EvalScoresNote: FC<EvalScoresNoteProps> = ({
  dataset,
  scores,
  annotatedN,
  checkCount = true,
}) => {
  const name = dataset === 'test' ? 'test' : 'validation';
  const scored = scoredCount(scores);
  const outdated = checkCount && scored > 0 && annotatedN != null && scored !== annotatedN;
  return (
    <>
      <div className="explanations">
        Scores are not updated automatically: compute predictions again if you changed the {name}{' '}
        set annotations.
      </div>
      {outdated && (
        <div className="alert alert-warning py-2 small my-2" role="alert">
          The {name} scores were computed on {scored} annotated elements, {annotatedN} are annotated
          now. Compute predictions again to update them.
        </div>
      )}
    </>
  );
};
