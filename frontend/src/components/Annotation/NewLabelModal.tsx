import { FC, FormEvent, useEffect, useState } from 'react';
import { Modal } from 'react-bootstrap';
import { useAddLabel } from '../../core/api';

interface NewLabelModalProps {
  show: boolean;
  onHide: () => void;
  projectSlug: string | null;
  currentScheme: string | null;
  availableLabels: string[];
}

// small modal to add a label to the current scheme without leaving the annotation
export const NewLabelModal: FC<NewLabelModalProps> = ({
  show,
  onHide,
  projectSlug,
  currentScheme,
  availableLabels,
}) => {
  const { addLabel } = useAddLabel(projectSlug, currentScheme);
  const [label, setLabel] = useState('');

  useEffect(() => {
    if (show) setLabel('');
  }, [show]);

  const name = label.trim();
  const error = name.includes('|')
    ? 'Labels name cannot contain "|"'
    : availableLabels.includes(name)
      ? 'This label already exists'
      : null;

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!name || error) return;
    await addLabel(name);
    onHide();
  };

  return (
    <Modal show={show} onHide={onHide} size="sm" id="new-label-modal">
      <Modal.Header closeButton>
        <Modal.Title>New label</Modal.Title>
      </Modal.Header>
      <Modal.Body>
        <form onSubmit={submit} className="d-flex flex-column gap-2">
          <input
            type="text"
            className={error ? 'form-control is-invalid' : 'form-control'}
            placeholder="Label name"
            value={label}
            onChange={(e) => setLabel(e.target.value)}
            autoFocus
          />
          {error && <div className="invalid-feedback d-block">{error}</div>}
          <div className="d-flex justify-content-end gap-2">
            <button type="button" className="btn btn-outline-secondary" onClick={onHide}>
              Cancel
            </button>
            <button type="submit" className="btn btn-primary-action" disabled={!name || !!error}>
              Add
            </button>
          </div>
        </form>
      </Modal.Body>
    </Modal>
  );
};
