import { FC, useEffect, useMemo, useState } from 'react';
import { useParams } from 'react-router-dom';
import {
  useDeleteImageModel,
  useDeleteQuickModel,
  useModelInformations,
  useStatistics,
} from '../core/api';
import { useAppContext } from '../core/useAppContext';
import { skipScores, sortDatesAsStrings } from '../core/utils';
import { MLStatisticsModel } from '../types';
import { DisplayScoresMenu } from './DisplayScoresMenu';
import { DisplayTrainingProcesses } from './DisplayTrainingProcesses';
import { EvalScoresNote, EvaluationMode } from './EvalScoresNote';
import { ModelsPillDisplay } from './ModelsPillDisplay';
import { ValidateButtons } from './ValidateButton';

/**
 * Image-project counterpart of ModelEvaluation: shows scores for Quick + ViT models.
 */
export const ImageModelEvaluation: FC<{ mode?: EvaluationMode }> = ({ mode = 'validation' }) => {
  const { projectName: projectSlug } = useParams();
  const {
    appContext: { currentScheme, currentProject, isComputing },
  } = useAppContext();

  const isTest = mode === 'test';
  const evalDataset = isTest ? 'test' : 'valid';
  const hasEvalSet = isTest ? currentProject?.params.test : currentProject?.params.valid;
  const skip = skipScores(mode, !!currentProject?.params.valid);
  const { statistics } = useStatistics(projectSlug || null, currentScheme || null);
  const annotatedN = isTest ? statistics?.test_annotated_n : statistics?.valid_annotated_n;

  // quickmodel selector
  const availableQuickModels = useMemo(
    () => currentProject?.quickmodel.available[currentScheme || ''] || [],
    [currentProject?.quickmodel, currentScheme],
  );
  const [currentQuickModelName, setCurrentQuickModelName] = useState<string | null>(null);
  const { deleteQuickModel } = useDeleteQuickModel(projectSlug || null);

  // image model selector
  const availableImageModels = useMemo(
    () => currentProject?.imagemodels?.available[currentScheme || ''] || {},
    [currentProject?.imagemodels, currentScheme],
  );
  const [currentImageModel, setCurrentImageModel] = useState<string | null>(null);
  const { deleteImageModel } = useDeleteImageModel(projectSlug || null);

  const { model: imageModelInformations, reFetch: reFetchImageModelInformations } =
    useModelInformations(projectSlug || null, currentImageModel || null, 'image', isComputing);
  const { model: quickModelInformations, reFetch: reFetchQuickModelInformations } =
    useModelInformations(projectSlug || null, currentQuickModelName || null, 'quick', isComputing);

  const [currentModel, setCurrentModel] = useState<{ name: string; kind: string } | null>(null);
  useEffect(() => {
    if (currentQuickModelName) {
      setCurrentModel({ name: currentQuickModelName, kind: 'quick' });
      setCurrentImageModel(null);
    }
  }, [currentQuickModelName]);
  useEffect(() => {
    if (currentImageModel) {
      setCurrentModel({ name: currentImageModel, kind: 'image' });
      setCurrentQuickModelName(null);
    }
  }, [currentImageModel]);

  // test scores stay hidden until asked for, for each model
  const [revealed, setRevealed] = useState(false);
  useEffect(() => setRevealed(false), [currentModel]);

  useEffect(() => {
    if (currentImageModel) reFetchImageModelInformations();
  }, [currentImageModel, isComputing, reFetchImageModelInformations, currentProject]);
  useEffect(() => {
    if (currentQuickModelName) reFetchQuickModelInformations();
  }, [currentQuickModelName, isComputing, reFetchQuickModelInformations, currentProject]);

  // in test mode, what to show instead of the scores (null = show them)
  const testGate = (hasTestScores: boolean) => {
    if (!isTest || (hasTestScores && revealed)) return null;
    if (!hasTestScores)
      return (
        <div className="text-muted my-3">
          No test scores for this model yet. Compute predictions to get them.
        </div>
      );
    return (
      <button className="btn-secondary-action my-3" onClick={() => setRevealed(true)}>
        Show test scores
      </button>
    );
  };

  if (isTest && !hasEvalSet)
    return (
      <div className="alert alert-info m-3">
        No test set for this project. You can add one in the project settings.
      </div>
    );

  return (
    <div>
      <div>
        <span className="fw-semibold text-muted small">Quick Models</span>
        <ModelsPillDisplay
          modelNames={availableQuickModels
            .sort((a, b) => sortDatesAsStrings(a?.time, b?.time, true))
            .map((m) => m.name)}
          currentModelName={currentQuickModelName}
          setCurrentModelName={setCurrentQuickModelName}
          deleteModelFunction={deleteQuickModel}
        />
      </div>
      <div>
        <span className="fw-semibold text-muted small">Image Models</span>
        <ModelsPillDisplay
          modelNames={Object.values(availableImageModels)
            .sort((a, b) => sortDatesAsStrings(a?.time, b?.time, true))
            .map((m) => (m ? m.name : ''))}
          currentModelName={currentImageModel}
          setCurrentModelName={setCurrentImageModel}
          deleteModelFunction={deleteImageModel}
        />
      </div>

      {isComputing && (
        <DisplayTrainingProcesses
          projectSlug={projectSlug || null}
          processes={currentProject?.imagemodels?.training}
          displayStopButton={isComputing}
          stopKind="image"
        />
      )}

      <hr className="my-4" />

      {!isTest && !hasEvalSet && (
        <div className="explanations">
          No validation set for this project: scores are computed on the annotated elements of the
          train set not used for training (Train (eval)).
        </div>
      )}

      {quickModelInformations && currentModel && (
        <>
          <ValidateButtons
            modelName={currentQuickModelName}
            kind="quick"
            id="compute-validate"
            style={{ margin: '8px 0px', color: 'white' }}
            existingPrediction={isTest && !!quickModelInformations.scores.test_scores}
          />
          {hasEvalSet && (
            <EvalScoresNote
              dataset={evalDataset}
              scores={quickModelInformations.scores[`${evalDataset}_scores`] as MLStatisticsModel}
              annotatedN={annotatedN}
              checkCount={
                !((quickModelInformations?.params?.exclude_labels as unknown as string[]) || [])
                  .length
              }
            />
          )}
          {testGate(!!quickModelInformations.scores.test_scores) || (
            <DisplayScoresMenu
              scores={quickModelInformations.scores as unknown as Record<string, MLStatisticsModel>}
              modelName={currentQuickModelName || ''}
              skip={skip}
              projectSlug={projectSlug || null}
              exclude_labels={
                (quickModelInformations?.params?.exclude_labels as unknown as string[]) || []
              }
            />
          )}
        </>
      )}

      {imageModelInformations && currentModel && (
        <>
          <ValidateButtons
            modelName={currentImageModel}
            kind="image"
            id="compute-validate"
            style={{ margin: '8px 0px', color: 'white' }}
            existingPrediction={isTest && !!imageModelInformations.scores.test_scores}
          />
          {hasEvalSet && (
            <EvalScoresNote
              dataset={evalDataset}
              scores={imageModelInformations.scores[`${evalDataset}_scores`] as MLStatisticsModel}
              annotatedN={annotatedN}
            />
          )}
          {testGate(!!imageModelInformations.scores.test_scores) || (
            <DisplayScoresMenu
              scores={imageModelInformations.scores as unknown as Record<string, MLStatisticsModel>}
              modelName={currentImageModel || ''}
              skip={skip}
              projectSlug={projectSlug || null}
            />
          )}
        </>
      )}
    </div>
  );
};
