import { useMemo, useState } from 'react'
import type { MemoryGraph } from '@/api/types'
import { KIND_COLOR, KIND_LABEL } from '@/lib/format'

const WIDTH = 900
const HEIGHT = 420
const ITERATIONS = 260

interface Placed {
  id: string
  x: number
  y: number
  r: number
  label: string
  kind: keyof typeof KIND_COLOR
  importance: number
}

/**
 * Deterministic force-directed layout.
 *
 * Rolled by hand rather than pulling in d3-force: the graph is capped at a few
 * hundred nodes, the whole simulation is ~40 lines, and running it in a `useMemo`
 * with a seeded start means the same memories always land in the same place —
 * a layout that reshuffles on every render is unreadable.
 */
function layout(graph: MemoryGraph): Placed[] {
  const nodes = graph.nodes.map((node, index) => {
    // Golden-angle spiral seed: spreads nodes evenly with no RNG involved.
    const angle = index * 2.399963
    const radius = 20 + 16 * Math.sqrt(index)
    return {
      ...node,
      x: WIDTH / 2 + radius * Math.cos(angle),
      y: HEIGHT / 2 + radius * Math.sin(angle),
      vx: 0,
      vy: 0,
    }
  })

  const index = new Map(nodes.map((node, position) => [node.id, position]))
  const edges = graph.edges
    .map((edge) => ({
      a: index.get(edge.source),
      b: index.get(edge.target),
      weight: edge.weight,
    }))
    .filter((edge): edge is { a: number; b: number; weight: number } => edge.a !== undefined && edge.b !== undefined)

  const repulsion = 2600
  const centering = 0.0016

  for (let step = 0; step < ITERATIONS; step += 1) {
    const cooling = 1 - step / ITERATIONS

    for (let i = 0; i < nodes.length; i += 1) {
      for (let j = i + 1; j < nodes.length; j += 1) {
        const dx = nodes[j].x - nodes[i].x
        const dy = nodes[j].y - nodes[i].y
        const distanceSq = dx * dx + dy * dy || 0.01
        const distance = Math.sqrt(distanceSq)
        const force = repulsion / distanceSq
        const fx = (dx / distance) * force
        const fy = (dy / distance) * force
        nodes[i].vx -= fx
        nodes[i].vy -= fy
        nodes[j].vx += fx
        nodes[j].vy += fy
      }
    }

    for (const edge of edges) {
      const source = nodes[edge.a]
      const target = nodes[edge.b]
      const dx = target.x - source.x
      const dy = target.y - source.y
      const distance = Math.sqrt(dx * dx + dy * dy) || 0.01
      // Similar memories should sit closer: rest length shrinks with weight.
      const rest = 150 - edge.weight * 90
      const force = (distance - rest) * 0.02 * edge.weight
      const fx = (dx / distance) * force
      const fy = (dy / distance) * force
      source.vx += fx
      source.vy += fy
      target.vx -= fx
      target.vy -= fy
    }

    for (const node of nodes) {
      node.vx += (WIDTH / 2 - node.x) * centering
      node.vy += (HEIGHT / 2 - node.y) * centering
      node.x += node.vx * cooling * 0.5
      node.y += node.vy * cooling * 0.5
      node.vx *= 0.82
      node.vy *= 0.82
      node.x = Math.max(24, Math.min(WIDTH - 24, node.x))
      node.y = Math.max(24, Math.min(HEIGHT - 24, node.y))
    }
  }

  return nodes.map((node) => ({
    id: node.id,
    x: node.x,
    y: node.y,
    r: Math.max(5, Math.min(18, node.size)),
    label: node.label,
    kind: node.kind,
    importance: node.importance,
  }))
}

export function MemoryGraphView({ graph }: { graph: MemoryGraph }) {
  const placed = useMemo(() => layout(graph), [graph])
  const [hovered, setHovered] = useState<Placed | null>(null)

  const positions = useMemo(
    () => new Map(placed.map((node) => [node.id, node])),
    [placed],
  )

  if (!placed.length) {
    return <p className="faint small">Not enough memories yet to draw a graph.</p>
  }

  return (
    <>
      <div className="graph-wrap">
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} width="100%" height="100%" role="img"
             aria-label="Memory similarity graph">
          <g>
            {graph.edges.map((edge, position) => {
              const a = positions.get(edge.source)
              const b = positions.get(edge.target)
              if (!a || !b) return null
              return (
                <line
                  key={position}
                  x1={a.x}
                  y1={a.y}
                  x2={b.x}
                  y2={b.y}
                  stroke="#2f3548"
                  strokeWidth={0.5 + edge.weight * 2}
                  strokeOpacity={0.25 + edge.weight * 0.5}
                />
              )
            })}
          </g>
          <g>
            {placed.map((node) => (
              <circle
                key={node.id}
                className="graph-node"
                cx={node.x}
                cy={node.y}
                r={node.r}
                fill={KIND_COLOR[node.kind]}
                fillOpacity={hovered && hovered.id !== node.id ? 0.3 : 0.85}
                stroke="#0b0d12"
                strokeWidth={1.5}
                onMouseEnter={() => setHovered(node)}
                onMouseLeave={() => setHovered(null)}
              />
            ))}
          </g>
        </svg>
        {hovered && (
          <div
            className="graph-tooltip"
            style={{
              left: `${(hovered.x / WIDTH) * 100}%`,
              top: `${(hovered.y / HEIGHT) * 100}%`,
              transform: 'translate(-50%, -140%)',
            }}
          >
            <div style={{ color: KIND_COLOR[hovered.kind], fontWeight: 600, fontSize: 11 }}>
              {KIND_LABEL[hovered.kind]} · {hovered.importance.toFixed(1)}/10
            </div>
            {hovered.label}
          </div>
        )}
      </div>
      <div className="chip-row mt-2">
        {(Object.keys(KIND_COLOR) as (keyof typeof KIND_COLOR)[]).map((kind) => (
          <span key={kind} className="chip" style={{ borderColor: `${KIND_COLOR[kind]}55` }}>
            <span style={{ color: KIND_COLOR[kind] }}>●</span> {KIND_LABEL[kind]}
          </span>
        ))}
      </div>
    </>
  )
}
