import { FC, useEffect } from 'react';
import { Modal } from 'react-bootstrap';
import { useBlocker } from 'react-router-dom';

/**
 * Ask confirmation before leaving the page; mount it only while changes are pending
 */
export const UnsavedChangesGuard: FC = () => {
  const blocker = useBlocker(
    ({ currentLocation, nextLocation }) => currentLocation.pathname !== nextLocation.pathname,
  );

  // closing or reloading the browser tab
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, []);

  return (
    <Modal show={blocker.state === 'blocked'} onHide={blocker.reset}>
      <Modal.Header>
        <Modal.Title>Unsaved changes</Modal.Title>
      </Modal.Header>
      <Modal.Body>
        You have annotations that you haven't saved yet. Are you sure you want to continue? They
        will be lost if you proceed.
      </Modal.Body>
      <Modal.Footer>
        <button className="btn btn-secondary" onClick={blocker.reset}>
          Cancel
        </button>
        <button className="btn btn-danger" onClick={blocker.proceed}>
          Leave
        </button>
      </Modal.Footer>
    </Modal>
  );
};
