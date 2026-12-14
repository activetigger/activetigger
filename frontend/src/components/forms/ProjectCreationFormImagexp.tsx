// Experimental image projects — see docs/image-projects-strategy.md
import { random } from 'lodash';
import { FC, useState } from 'react';
import { SubmitHandler, useForm } from 'react-hook-form';
import { useNavigate } from 'react-router-dom';
import Select from 'react-select';
import { getProjectStatus, useAddFeature, useCreateProject } from '../../core/api';
import { useNotifications } from '../../core/notifications';
import { useAppContext } from '../../core/useAppContext';
import { useChunkedUpload } from '../../core/useChunkedUpload';
import { getRandomName, loadFile } from '../../core/utils';
import { UploadProgressBar } from '../UploadProgressBar';

interface ImageFormValues {
  project_name: string;
  n_train: number;
  n_test: number;
  n_valid: number;
  files: FileList;
  random_selection: boolean;
  force_label: boolean;
  stratify_train: boolean;
  stratify_eval: boolean;
  clear_test: boolean;
  seed: number;
}

type Option = { value: string; label: string };

// multi-select on the columns of the metadata table
const ColumnsSelect: FC<{
  id: string;
  options: Option[];
  value: string[];
  onChange: (value: string[]) => void;
  disabled: boolean;
}> = ({ id, options, value, onChange, disabled }) => (
  <Select
    inputId={id}
    className="mb-2"
    options={options}
    isMulti
    isDisabled={disabled}
    value={options.filter((o) => value.includes(o.value))}
    onChange={(selected) => onChange(selected.map((o) => o.value))}
  />
);

export const ProjectCreationFormImagexp: FC = () => {
  const { register, handleSubmit, watch } = useForm<ImageFormValues>({
    defaultValues: {
      project_name: getRandomName('Project'),
      n_train: 100,
      n_test: 0,
      n_valid: 0,
      random_selection: true,
      force_label: false,
      stratify_train: false,
      stratify_eval: false,
      clear_test: false,
      seed: random(0, 10000),
    },
  });
  const stratify = watch('stratify_train') || watch('stratify_eval');
  const navigate = useNavigate();
  const { notify } = useNotifications();
  const { resetContext } = useAppContext();
  const createProject = useCreateProject();
  const { uploadChunked, progression, cancel } = useChunkedUpload();
  const addFeature = useAddFeature();
  const [submitting, setSubmitting] = useState(false);
  const [creationProgress, setCreationProgress] = useState<number | null>(null);
  const [computeEmbeddings, setComputeEmbeddings] = useState(true);
  const [batchSize, setBatchSize] = useState(16);

  // optional metadata table, matched to the images on the file name
  const [metadataFile, setMetadataFile] = useState<File | null>(null);
  const [columns, setColumns] = useState<Option[]>([]);
  const [nRows, setNRows] = useState(0);
  const [colId, setColId] = useState('');
  const [colsLabel, setColsLabel] = useState<string[]>([]);
  const [colsContext, setColsContext] = useState<string[]>([]);
  const [colsStratify, setColsStratify] = useState<string[]>([]);
  const [colSplit, setColSplit] = useState<string | null>(null);

  const onMetadataFile = async (file: File | null) => {
    setColId('');
    setColsLabel([]);
    setColsContext([]);
    setColsStratify([]);
    setColSplit(null);
    setColumns([]);
    setMetadataFile(null);
    if (!file) return;
    const table = await loadFile(file);
    if (table === null || table.headers.length === 0) {
      notify({ type: 'error', message: 'Error reading the metadata file (csv, xlsx or parquet).' });
      return;
    }
    setMetadataFile(file);
    setColumns(table.headers.filter((h) => h !== '').map((h) => ({ value: h, label: h })));
    setNRows(table.data.length);
    setColId(table.headers[0]);
  };

  const onSubmit: SubmitHandler<ImageFormValues> = async (data) => {
    if (!data.files || data.files.length === 0) {
      notify({ type: 'error', message: 'Please select a .zip archive of images' });
      return;
    }
    const file = data.files[0];
    if (!file.name.toLowerCase().endsWith('.zip')) {
      notify({ type: 'error', message: 'Only .zip archives are accepted for image projects' });
      return;
    }
    setSubmitting(true);
    try {
      // chunk-upload the zip; kind=image switches the backend validation
      const staged = await uploadChunked(file);
      const stagedMetadata = metadataFile ? await uploadChunked(metadataFile) : null;
      const splitByColumn = stagedMetadata !== null && colSplit !== null;
      const slug = await createProject({
        // the kind field is persisted in parameters JSON
        // (see ProjectBaseModel in api/activetigger/datamodels.py)
        kind: 'image',
        project_name: data.project_name,
        upload_id: staged.uploadId,
        metadata_upload_id: stagedMetadata?.uploadId ?? null,
        n_train: Number(data.n_train) || 0,
        n_test: Number(data.n_test) || 0,
        n_valid: Number(data.n_valid) || 0,
        cols_text: [],
        col_id: stagedMetadata ? colId : '',
        language: 'en',
        cols_label: stagedMetadata ? colsLabel : [],
        cols_context: stagedMetadata ? colsContext : [],
        cols_stratify: stagedMetadata && stratify ? colsStratify : [],
        col_split: splitByColumn ? colSplit : null,
        random_selection: data.random_selection,
        force_label: data.force_label && colsLabel.length > 0,
        stratify_train: data.stratify_train && colsStratify.length > 0,
        stratify_eval: data.stratify_eval && colsStratify.length > 0,
        clear_test: data.clear_test,
        seed: Number(data.seed) || 0,
      } as unknown as Parameters<typeof createProject>[0]);

      // wait for the project to actually be created before navigating
      // (mirrors the text-project flow in ProjectCreationForm.tsx)
      const maxDuration = 5 * 60 * 1000;
      const startTime = Date.now();
      const intervalId = setInterval(async () => {
        try {
          const status = await getProjectStatus(slug);
          if (status?.startsWith('error') || status === 'not existing') {
            clearInterval(intervalId);
            const errorDetail = status?.startsWith('error:')
              ? status.slice('error:'.length).trim()
              : null;
            notify({
              type: 'error',
              message: errorDetail
                ? `Project creation failed: ${errorDetail}`
                : 'Project creation failed.',
            });
            setSubmitting(false);
            navigate('/projects');
            return;
          }
          // Parse creation progress (e.g. "creating:45.2")
          if (status?.startsWith('creating:')) {
            const pct = parseFloat(status.split(':')[1]);
            if (!isNaN(pct)) setCreationProgress(pct);
            return;
          }
          if (status === 'creating') {
            return;
          }
          if (status === 'existing') {
            clearInterval(intervalId);
            // Fire image embedding computation from frontend, same pattern
            // as text projects do with sentence-embeddings.
            if (computeEmbeddings) {
              addFeature(slug, 'image-embeddings', 'default', true, {
                model: 'generic',
                batch_size: batchSize,
              });
            }
            resetContext();
            setSubmitting(false);
            navigate(`/projects/${slug}?fromCreatePage=true`);
            return;
          }
          if (Date.now() - startTime >= maxDuration) {
            clearInterval(intervalId);
            notify({
              type: 'error',
              message: 'Timeout during the creation of the project. Try again later.',
            });
            setSubmitting(false);
            navigate('/projects');
          }
        } catch (err) {
          console.error('Error polling project status:', err);
          clearInterval(intervalId);
          setSubmitting(false);
        }
      }, 1000);
    } catch (e) {
      notify({ type: 'error', message: String(e) });
      setSubmitting(false);
    }
  };

  return (
    <form onSubmit={handleSubmit(onSubmit)}>
      <div className="alert alert-warning small">
        Experimental: image projects support only a minimal workflow (no BERT, no regex). Expected
        input: a .zip of .png/.jpg images (file name = id, unique in the archive), max 8 GB, 100 MB
        per image.
      </div>
      <label className="form-label">Project name</label>
      <input className="form-control mb-2" {...register('project_name', { required: true })} />
      <label className="form-label">Images (.zip)</label>
      <input className="form-control mb-2" type="file" accept=".zip" {...register('files')} />
      <label className="form-label" htmlFor="metadata_file">
        Metadata table (optional)
      </label>
      <input
        id="metadata_file"
        className="form-control"
        type="file"
        accept=".csv,.xlsx,.parquet"
        disabled={submitting}
        onChange={(e) => onMetadataFile(e.target.files?.[0] ?? null)}
      />
      <div className="explanations mb-2" style={{ fontSize: 'smaller', fontWeight: 'normal' }}>
        csv, xlsx or parquet with one row per image: a column with the image file names (with or
        without extension) and columns for context, existing annotations or the train/valid/test
        split. Images without a row are kept.
      </div>
      {metadataFile && (
        <>
          <div className="mb-2">
            Rows in the table : <b>{nRows}</b>
          </div>
          <label className="form-label" htmlFor="col_id">
            Column with the image file names
          </label>
          <select
            id="col_id"
            className="form-select mb-2"
            disabled={submitting}
            value={colId}
            onChange={(e) => setColId(e.target.value)}
          >
            {columns.map((c) => (
              <option key={c.value} value={c.value}>
                {c.label}
              </option>
            ))}
          </select>
          <label className="form-label" htmlFor="cols_label">
            Column(s) for existing annotations (optional)
          </label>
          <ColumnsSelect
            id="cols_label"
            options={columns}
            value={colsLabel}
            onChange={setColsLabel}
            disabled={submitting}
          />
          <label className="form-label" htmlFor="cols_context">
            Column(s) for contextual information (optional)
          </label>
          <ColumnsSelect
            id="cols_context"
            options={columns}
            value={colsContext}
            onChange={setColsContext}
            disabled={submitting}
          />
        </>
      )}
      <div className="row">
        <div className="col">
          <label className="form-label">Train size (0 = all)</label>
          <input
            className="form-control"
            type="number"
            min={0}
            disabled={!!colSplit}
            {...register('n_train')}
          />
        </div>
        <div className="col">
          <label className="form-label">Test size</label>
          <input
            className="form-control"
            type="number"
            min={0}
            disabled={!!colSplit}
            {...register('n_test')}
          />
        </div>
        <div className="col">
          <label className="form-label">Valid size</label>
          <input
            className="form-control"
            type="number"
            min={0}
            disabled={!!colSplit}
            {...register('n_valid')}
          />
        </div>
      </div>
      <details className="mt-3">
        <summary>Advanced parameters</summary>
        {metadataFile && (
          <>
            <label className="form-label mt-2" htmlFor="col_split">
              Split by column (optional)
            </label>
            <Select
              inputId="col_split"
              options={columns}
              isClearable
              isDisabled={submitting}
              value={columns.find((o) => o.value === colSplit) ?? null}
              onChange={(selected) => setColSplit(selected ? selected.value : null)}
            />
            <div className="explanations" style={{ fontSize: 'smaller', fontWeight: 'normal' }}>
              Column whose values are "train", "valid" or "test". Images with another value, or
              without a row, are left out. Disables the other split options.
            </div>
          </>
        )}
        <div>
          <label htmlFor="random_selection">
            <input
              id="random_selection"
              type="checkbox"
              disabled={submitting || !!colSplit}
              {...register('random_selection')}
            />{' '}
            Select images at random (otherwise the order of the archive, without valid/test set)
          </label>
        </div>
        {metadataFile && (
          <>
            <div>
              <label htmlFor="force_label">
                <input
                  id="force_label"
                  type="checkbox"
                  disabled={submitting || !!colSplit || colsLabel.length === 0}
                  {...register('force_label')}
                />{' '}
                Prioritize images with a label in the train set
              </label>
            </div>
            <div>
              <label htmlFor="stratify_train">
                <input
                  id="stratify_train"
                  type="checkbox"
                  disabled={submitting || !!colSplit}
                  {...register('stratify_train')}
                />{' '}
                Stratify train set
              </label>
            </div>
            <div>
              <label htmlFor="stratify_eval">
                <input
                  id="stratify_eval"
                  type="checkbox"
                  disabled={submitting || !!colSplit}
                  {...register('stratify_eval')}
                />{' '}
                Stratify valid/test set
              </label>
            </div>
            {stratify && (
              <>
                <label className="form-label" htmlFor="cols_stratify">
                  Column(s) used for stratification
                </label>
                <ColumnsSelect
                  id="cols_stratify"
                  options={columns}
                  value={colsStratify}
                  onChange={setColsStratify}
                  disabled={submitting}
                />
              </>
            )}
            <div>
              <label htmlFor="clear_test">
                <input
                  id="clear_test"
                  type="checkbox"
                  disabled={submitting || colsLabel.length === 0}
                  {...register('clear_test')}
                />{' '}
                Drop annotations for the test set
              </label>
            </div>
          </>
        )}
        <label htmlFor="seed" className="d-flex align-items-center">
          Seed
          <input
            id="seed"
            type="number"
            min={0}
            step={1}
            disabled={submitting}
            className="w-25 ms-3"
            {...register('seed', { valueAsNumber: true })}
          />
        </label>
        <div className="d-flex align-items-center gap-2 mt-2">
          <label htmlFor="compute_embeddings" className="m-0">
            <input
              id="compute_embeddings"
              type="checkbox"
              disabled={submitting}
              checked={computeEmbeddings}
              onChange={() => setComputeEmbeddings(!computeEmbeddings)}
            />{' '}
            Compute image embeddings
          </label>
          {computeEmbeddings && (
            <label className="batch-size-label">
              batch
              <input
                type="number"
                min={1}
                max={512}
                value={batchSize}
                onChange={(e) => setBatchSize(Math.max(1, parseInt(e.target.value) || 1))}
                title="Batch size for embedding computation"
                disabled={submitting}
                style={{ width: 60, marginLeft: 4 }}
              />
            </label>
          )}
        </div>
      </details>
      <button type="submit" className="btn btn-primary mt-3" disabled={submitting}>
        {submitting ? 'Creating…' : 'Create image project'}
      </button>
      {submitting && <UploadProgressBar progression={progression} cancel={cancel} />}
      {submitting && creationProgress !== null && (
        <div className="mt-3 text-muted">
          <div className="d-flex align-items-center gap-2 mb-2">
            <div className="spinner-border spinner-border-sm" role="status" />
            <span>
              Extracting images and generating thumbnails ({Math.round(creationProgress)}%)...
            </span>
          </div>
          <div className="progress" style={{ height: 8 }}>
            <div
              className="progress-bar"
              role="progressbar"
              style={{ width: `${creationProgress}%` }}
            />
          </div>
        </div>
      )}
    </form>
  );
};
