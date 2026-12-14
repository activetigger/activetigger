import { FC, useState } from 'react';
import { Tab, Tabs } from 'react-bootstrap';
import { HiOutlineQuestionMarkCircle } from 'react-icons/hi';
import { useParams, useSearchParams } from 'react-router-dom';
import { Tooltip } from 'react-tooltip';
import { ImageModelEvaluation } from '../components/ImageModelEvaluation';
import { ImageModelManagement } from '../components/ImageModelManagement';
import { ProjectPageLayout } from '../components/layout/ProjectPageLayout';
import { ModelEvaluation } from '../components/ModelEvaluation';
import { ModelManagement } from '../components/ModelManagement';
import { ModelPredict } from '../components/ModelPredict';
import { ModelsPillDisplay } from '../components/ModelsPillDisplay';
import { QuickModelPredict } from '../components/QuickModelPredict';
import { useAppContext } from '../core/useAppContext';
import { sortDatesAsStrings } from '../core/utils';

/**
 * Component to manage model training. Dispatches on project kind:
 * text projects get the BERT-based UI, image projects get the image-classification UI
 * (ViT, ConvNeXt, EfficientNet, ...).
 */

export const ProjectModelPage: FC = () => {
  const { projectName: projectSlug } = useParams();
  const {
    appContext: { currentProject, currentScheme },
  } = useAppContext();

  // Allow deep-linking to a specific tab, e.g. /model/?tab=prediction from the Export page
  const [searchParams] = useSearchParams();
  const requestedTab = searchParams.get('tab');
  const [activeKey, setActiveKey] = useState<string>(
    requestedTab && ['models', 'evaluation', 'generalization', 'prediction'].includes(requestedTab)
      ? requestedTab
      : 'models',
  );
  const [predictionModel, setPredictionModel] = useState<string | null>(null);
  // only one model (quick or BERT/NER) is selected at a time in the Prediction tab
  const [quickPredictionModel, setQuickPredictionModel] = useState<string | null>(null);
  const isImage = currentProject?.params?.kind === 'image';

  // For span schemes the Prediction tab targets the trained NER models;
  // everything else targets the BERT models. Same UI, same component.
  const kindScheme =
    currentScheme && currentProject?.schemes.available[currentScheme]
      ? currentProject.schemes.available[currentScheme].kind || 'multiclass'
      : 'multiclass';
  const isNer = kindScheme === 'span';
  const predictKind = isNer ? 'ner' : isImage ? 'image' : 'bert';
  const modelsLabel = isNer ? 'NER' : isImage ? 'image' : 'BERT';

  // Sort model names most-recent-first, matching the ordering used in the
  // Training and Evaluation tabs (`sortDatesAsStrings(..., ..., true)`).
  const bertModelsMap = isNer
    ? currentScheme
      ? currentProject?.nermodels?.available?.[currentScheme]
      : undefined
    : currentScheme
      ? (isImage ? currentProject?.imagemodels : currentProject?.languagemodels)?.available?.[
          currentScheme
        ]
      : undefined;
  const availableBertModels = Object.values(bertModelsMap || {})
    .sort((a, b) => sortDatesAsStrings(a?.time, b?.time, true))
    .map((m) => (m ? m.name : ''));

  const availableQuickModels =
    !isNer && currentScheme && currentProject?.quickmodel?.available?.[currentScheme]
      ? currentProject.quickmodel.available[currentScheme]
          .slice()
          .sort((a, b) => sortDatesAsStrings(a?.time, b?.time, true))
          .map((m) => m.name)
      : [];

  return (
    <ProjectPageLayout projectName={projectSlug} currentAction="model">
      <div className="container-fluid">
        <div className="row">
          <div className="col-12">
            <Tabs
              id="panel"
              className="mt-3"
              activeKey={activeKey}
              onSelect={(k) => setActiveKey(k || 'models')}
            >
              <Tab eventKey="models" title="Training">
                <div className="explanations ms-3">
                  {isImage ? 'Train quick and image models' : 'Train quick and BERT models'}
                </div>
                {isImage ? <ImageModelManagement /> : <ModelManagement />}
              </Tab>
              <Tab eventKey="evaluation" title="Evaluation">
                <div className="explanations ms-3">
                  Evaluate and compare your models on the validation set{' '}
                  <a className="evaldataset">
                    <HiOutlineQuestionMarkCircle />
                  </a>
                  .
                </div>
                <Tooltip anchorSelect=".evaldataset" place="top">
                  Use validation statistics to choose the best model (Train (eval) if the project
                  has no validation set). Test statistics are in the Generalization tab.
                  <br />
                </Tooltip>
                {isImage ? <ImageModelEvaluation /> : <ModelEvaluation />}
              </Tab>
              <Tab eventKey="generalization" title="Generalization" mountOnEnter unmountOnExit>
                <div className="explanations ms-3">
                  Examine the final generalization scores of your best model on the test set. Do
                  this once, at the end: do not choose models based on these scores.
                </div>
                {isImage ? <ImageModelEvaluation mode="test" /> : <ModelEvaluation mode="test" />}
              </Tab>
              <Tab eventKey="prediction" title="Prediction">
                <div className="explanations ms-3">
                  {isImage
                    ? 'Run a trained model on the full dataset.'
                    : 'Run a trained model on the full dataset or on an external dataset.'}{' '}
                  Once a prediction is computed, you can download it from the Export page.
                </div>
                {!isNer && (
                  <div className="ms-3 mt-3">
                    <span className="fw-semibold text-muted small">Quick Models</span>
                    {availableQuickModels.length === 0 ? (
                      <div className="text-muted small">
                        No quick model available for the current scheme. Train one in the Training
                        tab first.
                      </div>
                    ) : (
                      <>
                        <ModelsPillDisplay
                          modelNames={availableQuickModels}
                          currentModelName={quickPredictionModel}
                          setCurrentModelName={(name) => {
                            setQuickPredictionModel(name);
                            if (name) setPredictionModel(null);
                          }}
                        />
                        {quickPredictionModel && (
                          <QuickModelPredict
                            currentModel={quickPredictionModel}
                            allowExternal={!isImage}
                          />
                        )}
                      </>
                    )}
                  </div>
                )}
                <div className="ms-3 mt-4">
                  <span className="fw-semibold text-muted small">
                    {isImage ? 'Image' : modelsLabel} Models
                  </span>
                  {availableBertModels.length === 0 ? (
                    <div className="text-muted small">
                      No {modelsLabel} model available for the current scheme. Train one in the
                      Training tab first.
                    </div>
                  ) : (
                    <>
                      <ModelsPillDisplay
                        modelNames={availableBertModels}
                        currentModelName={predictionModel}
                        setCurrentModelName={(name) => {
                          setPredictionModel(name);
                          if (name) setQuickPredictionModel(null);
                        }}
                      />
                      {predictionModel && (
                        <div className="mt-3">
                          <ModelPredict currentModel={predictionModel} kind={predictKind} />
                        </div>
                      )}
                    </>
                  )}
                </div>
              </Tab>
            </Tabs>
          </div>
        </div>
      </div>
    </ProjectPageLayout>
  );
};
