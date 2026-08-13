import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ActivityPoint, BigFive, MoodPoint } from '@/api/types'
import { EMOTION_COLOR, EMOTIONS, TRAIT_LABEL, shortDate, titleCase } from '@/lib/format'

const AXIS = { fill: '#6b7387', fontSize: 11 }
const GRID = '#232838'

const tooltipStyle = {
  contentStyle: {
    background: '#171b25',
    border: '1px solid #2f3548',
    borderRadius: 8,
    fontSize: 12,
  },
  labelStyle: { color: '#9aa2b8' },
  itemStyle: { color: '#e8eaf0' },
}

export function PersonalityRadar({ traits }: { traits: BigFive }) {
  const data = Object.entries(traits).map(([trait, score]) => ({
    trait: TRAIT_LABEL[trait] ?? trait,
    score,
  }))
  return (
    <ResponsiveContainer width="100%" height={260}>
      <RadarChart data={data} outerRadius="72%">
        <PolarGrid stroke={GRID} />
        <PolarAngleAxis dataKey="trait" tick={{ ...AXIS, fontSize: 10.5 }} />
        <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
        <Radar
          dataKey="score"
          stroke="#7c8cff"
          fill="#7c8cff"
          fillOpacity={0.28}
          strokeWidth={2}
        />
        <Tooltip {...tooltipStyle} formatter={(value: number) => [`${value.toFixed(0)}/100`, 'Score']} />
      </RadarChart>
    </ResponsiveContainer>
  )
}

export function MoodTimeline({ points }: { points: MoodPoint[] }) {
  const data = points.map((point) => ({
    at: shortDate(point.at),
    valence: Number(point.valence.toFixed(3)),
    arousal: Number(point.arousal.toFixed(3)),
  }))
  return (
    <ResponsiveContainer width="100%" height={240}>
      <AreaChart data={data} margin={{ top: 8, right: 8, left: -22, bottom: 0 }}>
        <defs>
          <linearGradient id="valenceFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#7c8cff" stopOpacity={0.45} />
            <stop offset="100%" stopColor="#7c8cff" stopOpacity={0.02} />
          </linearGradient>
        </defs>
        <CartesianGrid stroke={GRID} strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="at" tick={AXIS} tickLine={false} axisLine={{ stroke: GRID }} minTickGap={24} />
        <YAxis domain={[-1, 1]} tick={AXIS} tickLine={false} axisLine={false} width={46} />
        {/* Zero is the meaningful baseline for valence — without it the shape lies. */}
        <ReferenceLine y={0} stroke="#3a4157" />
        <Tooltip {...tooltipStyle} />
        <Area
          type="monotone"
          dataKey="valence"
          stroke="#7c8cff"
          strokeWidth={2}
          fill="url(#valenceFill)"
          name="Valence"
        />
        <Area
          type="monotone"
          dataKey="arousal"
          stroke="#f078b0"
          strokeWidth={1.5}
          fill="none"
          strokeDasharray="4 3"
          name="Energy"
        />
      </AreaChart>
    </ResponsiveContainer>
  )
}

export function ActivityChart({ points }: { points: ActivityPoint[] }) {
  const data = points.map((point) => ({ ...point, label: shortDate(point.date) }))
  return (
    <ResponsiveContainer width="100%" height={200}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: -26, bottom: 0 }}>
        <CartesianGrid stroke={GRID} strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="label" tick={AXIS} tickLine={false} axisLine={{ stroke: GRID }} minTickGap={28} />
        <YAxis tick={AXIS} tickLine={false} axisLine={false} width={44} allowDecimals={false} />
        <Tooltip {...tooltipStyle} />
        <Bar dataKey="messages" stackId="a" fill="#7c8cff" name="Messages" radius={[0, 0, 0, 0]} />
        <Bar dataKey="memories" stackId="a" fill="#4dd0c4" name="Memories" radius={[3, 3, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  )
}

export function EmotionDistribution({ distribution }: { distribution: Record<string, number> }) {
  const data = EMOTIONS.map((emotion) => ({
    emotion: titleCase(emotion),
    key: emotion,
    share: Number(((distribution[emotion] ?? 0) * 100).toFixed(1)),
  })).filter((entry) => entry.share > 0)

  if (!data.length) {
    return <p className="faint small">No emotional readings recorded yet.</p>
  }

  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 8, bottom: 0 }}>
        <CartesianGrid stroke={GRID} strokeDasharray="3 3" horizontal={false} />
        <XAxis type="number" tick={AXIS} tickLine={false} axisLine={false} unit="%" />
        <YAxis
          type="category"
          dataKey="emotion"
          tick={AXIS}
          tickLine={false}
          axisLine={false}
          width={68}
        />
        <Tooltip {...tooltipStyle} formatter={(value: number) => [`${value}%`, 'Share']} />
        <Bar dataKey="share" radius={[0, 4, 4, 0]}>
          {data.map((entry) => (
            <Cell key={entry.key} fill={EMOTION_COLOR[entry.key]} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}
