import { FC, useState } from 'react';

import { usePredictElement } from '../core/api';
import { ElementPredictionModel } from '../types';

// test a model on a single text
export const PredictElement: FC<{
  projectSlug: string;
  modelName: string;
  scheme: string;
}> = ({ projectSlug, modelName, scheme }) => {
  const { predictElement } = usePredictElement(projectSlug);
  const [text, setText] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);
  const [result, setResult] = useState<ElementPredictionModel | null>(null);

  const predict = async () => {
    setLoading(true);
    setResult(null);
    try {
      setResult(await predictElement(modelName, scheme, text));
    } finally {
      setLoading(false);
    }
  };

  const probabilities = Object.entries(result?.probabilities ?? {})
    .map(([label, p]): [string, number] => [label, p ?? 0])
    .sort((a, b) => b[1] - a[1]);

  return (
    <div className="mt-3">
      <textarea
        className="form-control"
        rows={5}
        placeholder="Paste a text to see what the model predicts"
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
      <button
        className="btn-primary-action mt-2"
        onClick={predict}
        disabled={loading || text.trim() === ''}
      >
        {loading ? 'Predicting...' : 'Predict'}
      </button>
      {result && (
        <div className="mt-3">
          <div>
            Prediction:{' '}
            {result.prediction.length > 0 ? (
              result.prediction.map((label) => (
                <span key={label} className="badge text-bg-primary me-1">
                  {label}
                </span>
              ))
            ) : (
              <span className="text-muted">no label</span>
            )}
          </div>
          <table className="table table-sm mt-2 mb-0">
            <tbody>
              {probabilities.map(([label, p]) => (
                <tr key={label}>
                  <td style={{ width: '25%' }}>{label}</td>
                  <td>
                    <div className="progress">
                      <div className="progress-bar" style={{ width: `${p * 100}%` }} />
                    </div>
                  </td>
                  <td style={{ width: '4rem' }} className="text-end">
                    {p.toFixed(3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
