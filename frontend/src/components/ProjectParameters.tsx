import { FC, useState } from 'react';
import Modal from 'react-bootstrap/Modal';
import { useNavigate } from 'react-router-dom';
import { useDeleteProject } from '../core/api';
import { ProjectStateModel } from '../types';
import { ProjectUpdateForm } from './forms/ProjectUpdateForm';
import { ModelParametersTab } from './ModelParametersTab';

export interface ProjectParametersModel {
  project: ProjectStateModel;
  projectSlug: string;
}

export const ProjectParameters: FC<ProjectParametersModel> = ({ project, projectSlug }) => {
  const navigate = useNavigate();

  // modals to delete
  const [show, setShow] = useState(false);
  const handleClose = () => setShow(false);
  const handleShow = () => setShow(true);

  // show modify
  const [showModify, setShowModify] = useState(false);

  // function to delete project
  const deleteProject = useDeleteProject();
  const actionDelete = async () => {
    if (projectSlug) {
      await deleteProject(projectSlug);
      navigate(`/projects/`);
    }
  };

  return (
    <>
      <div className="explanations">Parameters of this project</div>

      <ModelParametersTab
        params={
          {
            'Project Name': project.params.project_name,
            'Project Slug': project.params.project_slug,
            Filename: project.params.filename,
            'Total Rows': project.params.n_total,
            ...(project.params.kind === 'image'
              ? {}
              : {
                  Language: project.params.language,
                  'Text Column': project.params.cols_text,
                  'Column ID': project.params.col_id,
                }),
            'Colums context': project.params.cols_context,
            ...(project.params.n_images_without_metadata != null
              ? {
                  'Images without metadata': project.params.n_images_without_metadata,
                  'Metadata rows without image': project.params.n_metadata_rows_without_image,
                }
              : {}),
            'Rows in train set': project.params.n_train,
            'Rows in test set': project.params.test ? project.params.n_test : 'Empty',
            'Rows in valid set': project.params.valid ? project.params.n_valid : 'Empty',
            'Stratify train set': project.params.stratify_train ? 'Yes' : 'No',
            'Stratify test set': project.params.stratify_eval ? 'Yes' : 'No',
            'Random Sample': project.params.random_selection ? 'Yes' : 'No',
            'Stratification columns':
              project.params.cols_stratify.length > 0
                ? project.params.cols_stratify.join(', ')
                : 'None',
          } as Record<string, unknown>
        }
      />
      <Modal show={showModify} onHide={() => setShowModify(false)} id="addfeature-modal">
        <Modal.Header closeButton>
          <Modal.Title>Change project parameters</Modal.Title>
        </Modal.Header>
        <Modal.Body>
          <div className="alert alert-warning">
            <strong>Note:</strong> Changing project parameters may affect your project : adding
            elements will delete features and quick models
          </div>
          <ProjectUpdateForm closeModal={() => setShowModify(false)} />
        </Modal.Body>
      </Modal>

      <div className="horizontal wrap">
        <button className="btn-primary-action" onClick={() => setShowModify(!showModify)}>
          Change parameters
        </button>
        <button onClick={handleShow} className="btn-danger">
          Delete project
        </button>
      </div>

      <div>
        <Modal show={show} onHide={handleClose}>
          <Modal.Header>
            <Modal.Title>Delete the project</Modal.Title>
          </Modal.Header>
          <Modal.Body>
            Do you really want to delete this project
            <div className="horizontal">
              <button onClick={handleClose} style={{ flex: '1 1 auto' }}>
                Cancel
              </button>
              <button className="btn-danger" onClick={actionDelete} style={{ flex: '1 1 auto' }}>
                Confirm
              </button>
            </div>
          </Modal.Body>
        </Modal>
      </div>
    </>
  );
};
