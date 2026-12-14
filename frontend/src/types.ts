import { ReactNode } from 'react';

import { components } from './generated/openapi';

/**
 * API data types
 * this file rename API data types from the generated ones to make our code cleaner
 * Types are generated in a components['schemas'] map which is hideous
 * we extract what we use little by little when needed
 */

export type UserModel = components['schemas']['UserModel'];
export type UserCredentialInput = components['schemas']['UserCredentialInput'];
export type UserCredentialPublic = components['schemas']['UserCredentialPublic'];

export type ProjectModel = components['schemas']['ProjectModel'];
export type ProjectBaseModel = components['schemas']['ProjectBaseModel'];
// Base type comes from the generated client. We extend it locally with an
// optional `nermodels` field until /models/ner/* makes it into the OpenAPI
// regen — mirrors api/activetigger/datamodels.py::ProjectStateModel.
export type NerModelsProjectStateModel = {
  options: Record<string, unknown>[];
  available: Record<string, Record<string, components['schemas']['LMStatusModel']>>;
  training: Record<string, components['schemas']['LMComputingOutModel']>;
  base_parameters: components['schemas']['LMParametersModel'];
};
export type ProjectStateModel = components['schemas']['ProjectStateModel'] & {
  nermodels?: NerModelsProjectStateModel | null;
};
export type ElementOutModel = components['schemas']['ElementOutModel'];

export type PrepareSessionModel = components['schemas']['PrepareSessionModel'];
export type PrepareSplitModel = components['schemas']['PrepareSplitModel'];
export type PrepareStatusModel = components['schemas']['PrepareStatusModel'];

export type LexicometricsModel = components['schemas']['LexicometricsModel'];
export type DistributionModel = components['schemas']['DistributionModel'];
export type TfidfWordTopDocumentsModel = components['schemas']['TfidfWordTopDocumentsModel'];
export type TfidfDocumentTopWordsModel = components['schemas']['TfidfDocumentTopWordsModel'];

export type AvailableProjectsModel = {
  created_by: string;
  created_at: string;
  parameters: ProjectModel;
  size: number | null;
  n_users?: number;
};
export type LoginParams = components['schemas']['Body_login_for_access_token_token_post'];

/**
 * Notifications
 */
export interface NotificationData {
  title?: ReactNode;
  message: ReactNode;
  type: 'success' | 'info' | 'warning' | 'error';
}

export type NotificationType = NotificationData & { id: number; createdAt: Date };

export type SchemeModel = components['schemas']['SchemeModel'];

export type FeatureModel = components['schemas']['FeatureModel'];

export type RequestNextModel = components['schemas']['NextInModel'];

export type AnnotationModel = components['schemas']['AnnotationModel'];
export type TableAnnotationsModel = components['schemas']['TableAnnotationsModel'];

export type QuickModelInModel = components['schemas']['QuickModelInModel'];

export type LMParametersModel = components['schemas']['LMParametersModel'];

export type EvalSetDataModel = components['schemas']['EvalSetDataModel'];

export type AnnotationsDataModel = components['schemas']['AnnotationsDataModel'];

export type ProjectionParametersModel = components['schemas']['ProjectionParametersModel'];

export type GenerationModelApi = components['schemas']['GenerationModelApi'];

export type ProjectUpdateModel = components['schemas']['ProjectUpdateModel'];

export type TextDatasetModel = components['schemas']['TextDatasetModel'];
export type ElementPredictionModel = components['schemas']['ElementPredictionModel'];

export type MLStatisticsModel = components['schemas']['MLStatisticsModel'];

export type ModelInformationsModel = components['schemas']['ModelInformationsModel'];

export type ModelScoresModel = components['schemas']['ModelScoresModel'];

export type ComputeBertopicModel = components['schemas']['ComputeBertopicModel'];

export type ModelDescriptionModel = components['schemas']['ModelDescriptionModel'];

export type FeaturesProjectStateModel = components['schemas']['FeaturesProjectStateModel'];

export type ProjectionOutModel = components['schemas']['ProjectionOutModel'];

export type FeatureDescriptionModelOut = components['schemas']['FeatureDescriptionModelOut'];

export type ActiveModel = components['schemas']['ActiveModel'];

export type ElementHistoryPoint = Omit<components['schemas']['AnnotationModel'], 'user'> & {
  element_text: string;
  skip?: boolean;
  durationMs?: number;
};

export interface FeatureDfmParameters {
  dfm_tfidf: string;
  ngrams: number;
  dfm_ngrams: number;
  dfm_min_term_freq: number;
  dfm_max_term_freq: number;
  dfm_norm: string;
  dfm_log: string;
}

export interface FeatureRegexParameters {
  value: string;
  regex_count?: boolean;
}

export interface FeatureDatasetParameters {
  dataset_type: string;
  dataset_col: string;
}

export interface FeatureFasttextParameters {
  model?: string;
}

export interface FeatureSbertParameters {
  model?: string;
  max_length_tokens?: number;
  batch_size?: number;
}

export interface FeatureBertEmbeddingsParameters {
  model?: string;
  pooling?: 'mean' | 'cls';
  max_length_tokens?: number;
  batch_size?: number;
}

export interface FeatureModelExtended {
  name: string;
  type: string;
  parameters:
    | null
    | FeatureSbertParameters
    | FeatureBertEmbeddingsParameters
    | FeatureDfmParameters
    | FeatureRegexParameters
    | FeatureDatasetParameters
    | FeatureFasttextParameters;
}

export interface SelectionConfig {
  mode: string;
  sample: string;
  labels?: string[];
  label_prob?: string; // label to use for maxprob selection
  frame?: number[];
  frameSelection?: boolean; // true/false to use frame to select
  filter?: string;
  users?: string[];
  prompt_id?: string; // saved prompt id, used when mode === 'prompt'
  // [min, max] cosine-similarity bounds when mode === 'prompt'. Both ends are
  // inclusive; undefined means no filtering.
  similarity_range?: [number, number];
}

// Prompt-based image selection (multimodal). Hand-written until
// `npm run generate` picks up the new backend routes/schemas.
export interface PromptOutModel {
  prompt_id: string;
  text: string;
  feature_name: string;
  user: string;
  created_at: string;
  // datasets ("all", "train", ...) with an exportable similarity file
  computed_datasets?: string[];
}

export interface PromptsProjectStateModel {
  available: PromptOutModel[];
  bindable_features: string[];
  training: Record<string, Record<string, string | null>>;
  // in-flight full-dataset similarity computations, keyed by prompt_id
  similarity_computing?: Record<string, Record<string, string | null>>;
}

export interface GenerateConfig {
  api?: string;
  endpoint?: string;
  token?: string;
  prompt?: string;
  promptId?: string;
  n_batch?: number;
  n_workers?: number;
  selectionMode?: string;
  dataset?: string;
  selectedModel?: GenModel & { api: string };
}

export interface DisplayConfig {
  interfaceType: string;
  displayAnnotation: boolean;
  displayPrediction: boolean;
  displayPredictionStat: boolean;
  displayContext: boolean;
  displayHistory: boolean;
  displayElementHistory: boolean;
  numberOfTokens: number;
  textFrameHeight: number;
  textFrameWidth: number;
  highlightText: string;
  labelsOrder?: string[];
  forceOneColumnLayout?: boolean;
  forceCompleteLabel?: boolean;
  displayFormat?: 'table' | 'cards';
  displayMeanAnnotationTime?: boolean;
  // focus mode modal: text size (% of normal) and text frame width (% of screen)
  focusFontSize?: number;
  focusTextWidth?: number;
  focusTextHeight?: number;
  // experimental: batch grid annotation for image projects.
  imageGridMode?: boolean;
  imageGridSize?: number;
}

export interface newBertModel {
  name?: string;
  base: string;
  parameters: LMParametersModel;
  dichotomize?: string;
  class_balance?: boolean;
  loss?: string;
  class_min_freq?: number;
  test_size?: number;
  exclude_labels: string[];
  max_length?: number;
  auto_max_length: boolean;
}

export interface newImageModel {
  name?: string;
  base: string;
  parameters: LMParametersModel;
  class_balance?: boolean;
  loss?: string;
  class_min_freq?: number;
  test_size?: number;
  exclude_labels: string[];
  fp16: boolean;
}

// Mirrors api/activetigger/datamodels.py::NerModelModel. Defined locally
// until the openapi client is regenerated for /models/ner/*.
export interface newNerModel {
  name?: string;
  base: string;
  parameters: LMParametersModel;
  test_size?: number;
  max_length?: number;
}

export interface EvalSetModel {
  col_id: string;
  cols_text: string[];
  cols_label?: string[];
  n_eval: number;
}

// Mirrors api/activetigger/datamodels.py::EvalSetImageModel. Defined locally
// because the openapi-generated client has not been regenerated yet.
export interface EvalSetImageModel {
  filename: string;
  n_eval?: number | null;
  labels_filename?: string | null;
  col_id?: string | null;
  col_label?: string | null;
  scheme?: string | null;
}

export type SupportedAPI = 'Ollama' | 'OpenAI' | 'HuggingFace' | 'OpenAICompatible';

export type GenModelAPI = { models: GenModel[] } & (
  | {
      name: 'Ollama';
      endpoint: string;
    }
  | {
      name: 'OpenAI';
      credentials: string;
    }
  | {
      name: 'HuggingFace';
      endpoint: string;
      credentials: string;
    }
);

export interface GenModel {
  id: number;
  slug: string;
  name: string;
  endpoint?: string;
  credentials?: string;
  // name of a credentials entry saved in the user account, resolved server-side
  saved_credentials?: string;
}
