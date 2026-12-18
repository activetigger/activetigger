import { FC, useState } from 'react';
import { FaCloudDownloadAlt } from 'react-icons/fa';

import { useGetPredictionsFile, usePredictOnDataset } from '../../core/api';
import { formatUploadError } from '../../core/HTTPError';
import { useNotifications } from '../../core/notifications';
import { useChunkedUpload } from '../../core/useChunkedUpload';
import { UploadProgressBar } from '../UploadProgressBar';

export interface ImportPredictionImagesProps {
  projectSlug: string;
  scheme: string;
  modelName: string;
  availablePredictionExternal?: boolean;
  batchSize?: number;
}

// prediction of an image model on an external zip of images
export const ImportPredictionImages: FC<ImportPredictionImagesProps> = ({
  projectSlug,
  scheme,
  modelName,
  availablePredictionExternal,
  batchSize,
}) => {
  const { getPredictionsFile } = useGetPredictionsFile(projectSlug || null);
  const { uploadChunked, progression, cancel } = useChunkedUpload();
  const predict = usePredictOnDataset();
  const { notify } = useNotifications();
  const [file, setFile] = useState<File | null>(null);
  const [launched, setLaunched] = useState(0);
  const [phase, setPhase] = useState<'uploading' | 'queuing' | null>(null);

  const onSubmit = async () => {
    if (!file) return;
    setPhase('uploading');
    let uploaded = false;
    try {
      const { uploadId } = await uploadChunked(file);
      uploaded = true;
      setPhase('queuing');
      // the file name is the id: id and cols_text are not used for images
      await predict(
        projectSlug,
        scheme,
        modelName,
        { id: 'image', cols_text: [], upload_id: uploadId },
        batchSize,
        'image',
      );
      setFile(null);
      setLaunched((k) => k + 1);
    } catch (error) {
      const raw = error instanceof Error ? error.message : String(error);
      notify({
        type: 'error',
        message: uploaded
          ? `Prediction kickoff failed: ${raw}`
          : formatUploadError(error, file.size),
      });
      console.error('Prediction on imported images failed:', error);
    } finally {
      setPhase(null);
    }
  };

  return (
    <div>
      <div className="explanations">
        Once the prediction is over, export it from the Export page. Watch out: if you predict on a
        new dataset, this will erase the previous one. The images are deleted from the server after
        the prediction.
      </div>
      {availablePredictionExternal && (
        <div className="alert alert-warning">
          You already have a prediction for this model.{' '}
          <a
            href="#"
            onClick={(e) => {
              e.preventDefault();
              getPredictionsFile(modelName, 'csv', 'external', scheme, 'image');
            }}
            className="text-blue-600 hover:underline"
          >
            You can export it <FaCloudDownloadAlt />.
          </a>{' '}
          If you continue, it will be replaced.
        </div>
      )}
      <div className="w-75">
        <label htmlFor="zipFile">
          Import images to predict (.zip of png/jpg, the file name is the id)
        </label>
        <input
          className="form-control"
          id="zipFile"
          type="file"
          accept=".zip"
          // reset the input once the prediction is launched
          key={launched}
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />
        {file && (
          <button className="btn-submit" onClick={onSubmit} disabled={phase !== null}>
            Launch the prediction on the imported images
          </button>
        )}
      </div>
      {phase !== null && (
        <UploadProgressBar
          progression={progression}
          cancel={phase === 'uploading' ? cancel : undefined}
          statusMessage={
            phase === 'queuing' ? 'Starting prediction on the server…' : 'Uploading images'
          }
          showProgress={phase === 'uploading'}
        />
      )}
    </div>
  );
};
