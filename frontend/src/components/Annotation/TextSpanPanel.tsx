import chroma from 'chroma-js';
import cx from 'classnames';
import { motion } from 'framer-motion';
import { CSSProperties, FC, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { FaCheck, FaForward, FaRegTrashAlt } from 'react-icons/fa';
import { MdClear } from 'react-icons/md';
import { useNavigate, useParams } from 'react-router-dom';
import { AnnotateBlendTag, TextAnnotateBlend } from 'react-text-annotate-blend';

import { useAnnotationSessionHistory } from '../../core/useHistory';
import { reorderLabels } from '../../core/utils';
import { DisplayConfig, ElementOutModel } from '../../types';

interface SpanInputProps {
  elementId: string;
  displayConfig: DisplayConfig;
  text: string;
  labels: string[];
  postAnnotation: (label: string, elementId: string, comment?: string) => void;
  lastTag?: string;
  element?: ElementOutModel;
}

// menu opened on a click on an annotated span
interface SpanMenu {
  span: AnnotateBlendTag;
  x: number;
  y: number;
}

const sameSpan = (a: AnnotateBlendTag, b: AnnotateBlendTag) =>
  a.start === b.start && a.end === b.end;

export const TextSpanPanel: FC<SpanInputProps> = ({
  elementId,
  displayConfig,
  text,
  postAnnotation,
  labels,
  lastTag,
  element,
}) => {
  const { projectName } = useParams();
  const navigate = useNavigate();
  const { addElementInAnnotationSessionHistory } = useAnnotationSessionHistory();

  const reorderedLabels = useMemo(
    () => reorderLabels(labels || [], displayConfig.labelsOrder || []),
    [displayConfig.labelsOrder, labels],
  );

  const [value, setValue] = useState<AnnotateBlendTag[]>([]);
  const [tag, setTag] = useState<string | null>(reorderedLabels[0] || null);
  const [comment, setComment] = useState<string>(
    element?.history ? element.history[0]?.comment || '' : '',
  );
  const [menu, setMenu] = useState<SpanMenu | null>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const lastMouseUp = useRef({ x: 0, y: 0 });

  useEffect(() => setComment(element?.history ? element.history[0]?.comment || '' : ''), [element]);

  useEffect(() => {
    if (lastTag) {
      setValue(JSON.parse(lastTag));
    } else {
      setValue([]);
    }
    setMenu(null);
  }, [lastTag]);

  useEffect(() => {
    if (!tag || !reorderedLabels.includes(tag)) setTag(reorderedLabels[0] || null);
  }, [reorderedLabels, tag]);

  // the library removes a span when it is clicked: open the label menu instead
  const handleChange = (next: AnnotateBlendTag[]) => {
    const isRemoval =
      next.length < value.length && next.every((n) => value.some((v) => sameSpan(n, v)));
    if (!isRemoval) {
      setValue(next);
      return;
    }
    const clicked = value.find((v) => !next.some((n) => sameSpan(n, v)));
    if (clicked) setMenu((prev) => prev ?? { span: clicked, ...lastMouseUp.current });
  };

  const setSpanLabel = (span: AnnotateBlendTag, label: string, color: string) => {
    setValue((prev) => prev.map((s) => (sameSpan(s, span) ? { ...s, tag: label, color } : s)));
    setMenu(null);
  };

  const removeSpan = (span: AnnotateBlendTag) => {
    setValue((prev) => prev.filter((s) => !sameSpan(s, span)));
    setMenu(null);
  };

  // close the menu on outside click, escape or scroll
  useEffect(() => {
    if (!menu) return;
    const onMouseDown = (ev: MouseEvent) => {
      if (!menuRef.current?.contains(ev.target as Node)) setMenu(null);
    };
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') setMenu(null);
    };
    const onScroll = (ev: Event) => {
      if (!menuRef.current?.contains(ev.target as Node)) setMenu(null);
    };
    document.addEventListener('mousedown', onMouseDown);
    document.addEventListener('keydown', onKeyDown);
    window.addEventListener('scroll', onScroll, true);
    return () => {
      document.removeEventListener('mousedown', onMouseDown);
      document.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('scroll', onScroll, true);
    };
  }, [menu]);

  const skipAnnotation = useCallback(() => {
    if (element)
      addElementInAnnotationSessionHistory(
        element.element_id,
        element.text,
        undefined,
        undefined,
        true,
      );
    navigate(`/projects/${projectName}/tag/`);
  }, [navigate, projectName, addElementInAnnotationSessionHistory, element]);

  const validateAnnotation = useCallback(() => {
    postAnnotation(JSON.stringify(value) || JSON.stringify([]), elementId, comment);
    setValue([]);
  }, [postAnnotation, value, elementId, comment]);

  useEffect(() => {
    const handler = (ev: KeyboardEvent) => {
      const activeElement = document.activeElement;
      const isFormField =
        activeElement?.tagName === 'INPUT' ||
        activeElement?.tagName === 'TEXTAREA' ||
        activeElement?.tagName === 'SELECT';
      if (isFormField) return;
      if (ev.key === 'Enter') {
        ev.preventDefault();
        validateAnnotation();
      }
      if (ev.key === 'ArrowRight') {
        ev.preventDefault();
        skipAnnotation();
      }
    };
    document.addEventListener('keydown', handler);
    return () => document.removeEventListener('keydown', handler);
  }, [validateAnnotation, skipAnnotation]);

  const colormap = chroma.scale('Paired').colors(reorderedLabels.length);
  const COLORS = Object.fromEntries(
    reorderedLabels.map((label, index) => [label, colormap[index]]),
  );
  const options = reorderedLabels.map((label) => ({
    value: label,
    label: label,
    color: COLORS[label],
  }));

  // keep the menu inside the window
  const menuHeight = Math.min((options.length + 1) * 34 + 12, 320);
  const menuStyle: CSSProperties | undefined = menu
    ? {
        left: Math.max(8, Math.min(menu.x, window.innerWidth - 240)),
        top:
          menu.y + 10 + menuHeight > window.innerHeight
            ? Math.max(8, menu.y - 10 - menuHeight)
            : menu.y + 10,
      }
    : undefined;

  return (
    <>
      <div className="annotation-frame" style={{ height: `${displayConfig.textFrameHeight}vh` }}>
        <motion.div
          animate={elementId ? { backgroundColor: ['#e8e9ff', '#f9f9f9'] } : {}}
          transition={{ duration: 1 }}
          onMouseUpCapture={(ev) => {
            lastMouseUp.current = { x: ev.clientX, y: ev.clientY };
          }}
        >
          <TextAnnotateBlend
            style={{
              fontSize: '1.2rem',
            }}
            markStyle={{ cursor: 'pointer' }}
            content={text || ''}
            onChange={handleChange}
            value={value || []}
            getSpan={(span) => {
              if (!tag) return span;
              return {
                ...span,
                tag: tag,
                color: tag && COLORS[tag],
              };
            }}
          />
        </motion.div>
      </div>
      {menu && (
        <div className="span-annotation-menu" ref={menuRef} style={menuStyle} role="menu">
          {options.map((opt) => (
            <button
              key={opt.value}
              type="button"
              role="menuitem"
              className={cx('span-annotation-menu-item', opt.value === menu.span.tag && 'active')}
              onClick={() => setSpanLabel(menu.span, opt.value, opt.color)}
            >
              <span className="swatch" style={{ backgroundColor: opt.color }} />
              <span className="name">{opt.label}</span>
              {opt.value === menu.span.tag && <FaCheck size={12} />}
            </button>
          ))}
          <button
            type="button"
            role="menuitem"
            className="span-annotation-menu-item remove"
            onClick={() => removeSpan(menu.span)}
          >
            <FaRegTrashAlt size={12} />
            <span className="name">Remove</span>
          </button>
        </div>
      )}
      <div className="tag-action-container">
        {options.map((opt) => (
          <button
            key={opt.value}
            type="button"
            onClick={() => setTag(opt.value)}
            className={cx('span-annotation-label-selector', opt.value === tag && 'active')}
            style={{ '--label-color': opt.color } as CSSProperties}
          >
            {opt.label}
          </button>
        ))}
        <button
          type="button"
          className="btn-annotate-general-action tag-action-button span-annotation-validate"
          onClick={validateAnnotation}
        >
          <FaCheck size={16} /> Validate
          <span className="badge hotkey">⏎</span>
        </button>
        <button
          type="button"
          className="btn-annotate-general-action tag-action-button"
          onClick={() => setValue([])}
        >
          <MdClear size={16} /> Clear annotations
        </button>
        <button
          type="button"
          className="btn-annotate-general-action tag-action-button"
          onClick={() => skipAnnotation()}
        >
          <FaForward size={16} /> Skip
          <span className="badge hotkey">→</span>
        </button>
        <textarea
          className="form-control annotation-comment"
          placeholder="Comment"
          value={comment}
          onChange={(e) => setComment(e.target.value)}
        />
      </div>
    </>
  );
};
