import MDEditor from '@uiw/react-md-editor';
import { FC } from 'react';
import rehypeSanitize from 'rehype-sanitize';

interface CodebookManagementProps {
  content: string;
  setContent: (content: string) => void;
  onSave: () => void;
  onCancel: () => void;
  confirmDiscard: boolean;
  onDiscard: () => void;
  onKeepEditing: () => void;
}

/**
 * TODO : there is a need to manage the multiuser
 */

export const CodebookManagement: FC<CodebookManagementProps> = ({
  content,
  setContent,
  onSave,
  onCancel,
  confirmDiscard,
  onDiscard,
  onKeepEditing,
}) => {
  return (
    <div>
      <MDEditor
        value={content}
        onChange={(value) => setContent(value ?? '')}
        previewOptions={{
          rehypePlugins: [[rehypeSanitize]],
        }}
      />
      {confirmDiscard ? (
        <div
          className="alert alert-warning d-flex justify-content-between align-items-center gap-2 mt-2 mb-0"
          role="alert"
        >
          <span>Are you sure you want to discard your changes?</span>
          <div className="d-flex gap-2 flex-shrink-0">
            <button className="btn btn-outline-secondary" onClick={onKeepEditing}>
              Keep editing
            </button>
            <button className="btn btn-danger" onClick={onDiscard}>
              Discard changes
            </button>
          </div>
        </div>
      ) : (
        <div className="d-flex justify-content-end gap-2 mt-2">
          <button className="btn btn-outline-secondary" onClick={onCancel}>
            Cancel
          </button>
          <button className="btn btn-primary-action" onClick={onSave}>
            Save
          </button>
        </div>
      )}
    </div>
  );
};
