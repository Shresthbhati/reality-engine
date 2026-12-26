"use client";

import { Disclosure } from "./InspectorParts";
import { parsePartsTree, type PartTreeNode } from "@/lib/inspector/parts-attributes-model";
import type { Entity } from "@/types/worldir";

interface InspectorPartsTreeProps {
  entity: Entity;
  entities: Record<string, Entity>;
  onSelectEntity: (id: string) => void;
  onFrameEntity?: (id: string) => void;
  testId?: string;
}

function renderNode(node: PartTreeNode, props: InspectorPartsTreeProps, depth: number) {
  const { onSelectEntity, onFrameEntity } = props;
  const hasChildren = node.children.length > 0;

  return (
    <li key={node.id} className="space-y-1.5">
      <button
        type="button"
        onClick={() => {
          onSelectEntity(node.id);
          onFrameEntity?.(node.id);
        }}
        className={`flex items-center gap-2 w-full min-w-0 truncate rounded px-2 py-1 text-left text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] cursor-pointer transition-colors ${depth === 0 ? "font-medium" : "font-normal text-[var(--text-tertiary)] hover:text-[var(--text-secondary)]"}`}
        title={node.type}
      >
        <span
          aria-hidden
          className="h-1.5 w-1.5 shrink-0 rounded"
          style={{ background: depth === 0 ? "var(--accent)" : "var(--border-subtle)" }}
        />
        <span className="truncate">{node.label}</span>
        {hasChildren && (
          <span className="ml-auto shrink-0 text-[10px] text-[var(--text-tertiary)]">{node.children.length}</span>
        )}
      </button>
      {hasChildren && (
        <ul className="ml-3 space-y-1 border-l border-[var(--border-subtle)] pl-3">
          {node.children.map((child) => renderNode(child, props, depth + 1))}
        </ul>
      )}
    </li>
  );
}

export function InspectorPartsTree({
  entity,
  entities,
  onSelectEntity,
  onFrameEntity,
  testId = "inspector-parts-tree",
}: InspectorPartsTreeProps) {
  const tree = parsePartsTree(entity.id, entities);

  return (
    <Disclosure title="Parts" testId={testId}>
      {tree.length === 0 ? (
        <p className="text-[12px] leading-relaxed text-[var(--text-tertiary)]">
          No parts recorded for this item.
        </p>
      ) : (
        <ul className="space-y-1 text-[11px]">
          {tree.map((node) => renderNode(node, { entity, entities, onSelectEntity, onFrameEntity }, 0))}
        </ul>
      )}
    </Disclosure>
  );
}

export default InspectorPartsTree;
