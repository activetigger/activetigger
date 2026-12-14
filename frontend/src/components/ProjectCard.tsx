import { FC, MouseEvent, useState } from 'react';
import { Button } from 'react-bootstrap';
import Modal from 'react-bootstrap/Modal';
import { FaRegFileAlt, FaRegTrashAlt, FaUsers } from 'react-icons/fa';
import { HiOutlineDocumentText, HiOutlinePhotograph } from 'react-icons/hi';
import { useNavigate } from 'react-router-dom';
import { useDeleteProject, useGetProjectSummary } from '../core/api';
import { downloadSummaryMd, ProjectSummary } from '../core/projectSummary';
import { displayTime } from '../core/utils';
import { AvailableProjectsModel } from '../types';

interface ProjectCardProps {
  project: AvailableProjectsModel;
  resetContext: (() => void) | undefined;
}

export const ProjectCard: FC<ProjectCardProps> = ({ project, resetContext }) => {
  const [showDelete, setShowDelete] = useState(false);
  const [summaryLoading, setSummaryLoading] = useState(false);
  const handleClose = () => setShowDelete(false);
  const handleShow = () => setShowDelete(true);
  const navigate = useNavigate();

  // function to delete project
  const deleteProject = useDeleteProject();
  const actionDelete = async () => {
    await deleteProject(project.parameters.project_slug);
    handleClose();
    navigate(0);
  };

  // function to navigate to the project page
  const navigateToProject = () => {
    if (resetContext) resetContext();
    navigate(`/projects/${project.parameters.project_slug}?fromProjectPage=true`);
  };

  // download a Markdown lab-notebook summary of the project
  const getProjectSummary = useGetProjectSummary();
  const handleDownloadSummary = async (e: MouseEvent) => {
    e.stopPropagation();
    if (summaryLoading) return;
    setSummaryLoading(true);
    try {
      const data = (await getProjectSummary(project.parameters.project_slug)) as ProjectSummary;
      downloadSummaryMd(data, project.parameters.project_slug);
    } finally {
      setSummaryLoading(false);
    }
  };

  return (
    <div key={project.parameters.project_slug} id="project-card">
      <div onClick={navigateToProject} className="clickable-zone">
        <h3 className="projecttitle">
          {project.parameters.kind === 'image' ? (
            <HiOutlinePhotograph size={18} title="Image project" className="me-1 text-muted" />
          ) : (
            <HiOutlineDocumentText size={18} title="Text project" className="me-1 text-muted" />
          )}
          {project.parameters.project_name}
        </h3>
        <p className="projectdetails">
          <span id="key">Creator: </span>
          <span id="value">{project.created_by}</span>
        </p>
        <p className="projectdetails">
          <span id="key">Created: </span>
          <span id="value">{displayTime(project.created_at)}</span>
        </p>

        {project.size != null && <span className="badge info">memory {project.size} Mo</span>}
        {(project.n_users ?? 1) > 1 && (
          <span className="badge" title={`Shared between ${project.n_users} users`}>
            <FaUsers className="me-1" />
            shared ({project.n_users})
          </span>
        )}
      </div>
      <div className="card-actions">
        <div
          onClick={handleDownloadSummary}
          className="summary-wrapper"
          title="Download project summary (Markdown)"
        >
          <FaRegFileAlt size={20} style={{ opacity: summaryLoading ? 0.4 : 1 }} />
        </div>
        <div
          onClick={(e) => {
            e.stopPropagation();
            handleShow();
          }}
          className="trash-wrapper"
          title="Delete project"
        >
          <FaRegTrashAlt size={20} />
        </div>
      </div>
      <Modal show={showDelete} onHide={handleClose}>
        <Modal.Header>
          <Modal.Title>Delete the project</Modal.Title>
        </Modal.Header>
        <Modal.Body>
          Do you really want to delete the project {project.parameters.project_name}?
        </Modal.Body>
        <Modal.Footer>
          <Button variant="danger" onClick={actionDelete} key="delete">
            Delete
          </Button>
          <Button variant="secondary" onClick={handleClose} key="cancel">
            Exit
          </Button>
        </Modal.Footer>
      </Modal>
    </div>
  );
};
