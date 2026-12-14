import MDEditor from '@uiw/react-md-editor';
import { FC, useEffect, useState } from 'react';
import { Modal } from 'react-bootstrap';
import { MdDriveFileRenameOutline } from 'react-icons/md';
import { useGetSchemeCodebook, usePostSchemeCodebook } from '../core/api';
import { CodebookManagement } from './CodeBookManagement';

interface CodebookModalProps {
  show: boolean;
  onHide: () => void;
  projectSlug: string | null;
  currentScheme: string | null;
  canEdit?: boolean;
  startInEdit?: boolean; // open directly in the editor
  onSaved?: () => void;
}

// modal to read the codebook of a scheme and edit it in place
export const CodebookModal: FC<CodebookModalProps> = ({
  show,
  onHide,
  projectSlug,
  currentScheme,
  canEdit,
  startInEdit,
  onSaved,
}) => {
  const { codebook, time, reFetchCodebook } = useGetSchemeCodebook(projectSlug, currentScheme);
  const { postCodebook } = usePostSchemeCodebook(projectSlug, currentScheme);
  const [editing, setEditing] = useState(false);
  const [modifiedCodebook, setModifiedCodebook] = useState('');
  const [confirmDiscard, setConfirmDiscard] = useState(false);
  const hasChanges = editing && modifiedCodebook !== (codebook || '');

  const stopEditing = () => {
    setConfirmDiscard(false);
    // opened as an editor only: leaving the editor closes the modal
    if (startInEdit) onHide();
    else setEditing(false);
  };

  // on opening: go straight to the editor, or show the last version
  useEffect(() => {
    setConfirmDiscard(false);
    if (show && startInEdit && canEdit) {
      setModifiedCodebook(codebook || '');
      setEditing(true);
    } else {
      setEditing(false);
      if (show) reFetchCodebook();
    }
    // only react to the modal opening/closing
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [show]);

  // leaving the editor discards, after confirmation if there are changes
  const requestStopEditing = () => {
    if (hasChanges) setConfirmDiscard(true);
    else stopEditing();
  };

  const saveCodebook = async () => {
    if (hasChanges) {
      await postCodebook(modifiedCodebook, time || '');
      reFetchCodebook();
      onSaved?.();
    }
    stopEditing();
  };

  return (
    <Modal
      show={show}
      onHide={() => {
        if (hasChanges) setConfirmDiscard(true);
        else onHide();
      }}
      size="xl"
    >
      <Modal.Header closeButton>
        <Modal.Title className="d-flex align-items-center gap-2">
          {editing ? 'Edit your current codebook' : 'Codebook'}
          {canEdit && !editing && (
            <button
              className="btn btn-link p-0"
              title="Edit codebook"
              onClick={() => {
                setModifiedCodebook(codebook || '');
                setEditing(true);
              }}
            >
              <MdDriveFileRenameOutline size={20} />
            </button>
          )}
        </Modal.Title>
      </Modal.Header>
      <Modal.Body data-color-mode="light">
        {editing ? (
          <CodebookManagement
            content={modifiedCodebook}
            setContent={(content) => {
              setModifiedCodebook(content);
              setConfirmDiscard(false);
            }}
            onSave={saveCodebook}
            onCancel={requestStopEditing}
            confirmDiscard={confirmDiscard}
            onDiscard={stopEditing}
            onKeepEditing={() => setConfirmDiscard(false)}
          />
        ) : (
          <MDEditor.Markdown source={codebook || ''} style={{ backgroundColor: 'transparent' }} />
        )}
      </Modal.Body>
    </Modal>
  );
};
