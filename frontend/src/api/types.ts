/** Mirrors the Pydantic contracts in `backend/app/schemas`. */

export type MemoryKind = 'episodic' | 'semantic' | 'preference' | 'reflection'
export type MemorySource = 'chat' | 'manual' | 'onboarding' | 'import' | 'reflection'
export type MessageRole = 'user' | 'twin' | 'system'
export type Emotion = 'joy' | 'sadness' | 'anger' | 'fear' | 'surprise' | 'love' | 'neutral'
export type RecommendationStatus = 'new' | 'accepted' | 'dismissed'
export type RecommendationCategory =
  | 'wellbeing'
  | 'productivity'
  | 'learning'
  | 'social'
  | 'creative'
  | 'reflection'

export interface User {
  id: number
  email: string
  full_name: string
  is_active: boolean
  onboarded_at: string | null
  created_at: string
}

export interface TokenResponse {
  access_token: string
  token_type: string
  expires_in: number
  user: User
}

export interface BigFive {
  openness: number
  conscientiousness: number
  extraversion: number
  agreeableness: number
  neuroticism: number
}

export interface StyleMetrics {
  avg_sentence_length: number
  avg_word_length: number
  vocabulary_richness: number
  formality: number
  emoji_rate: number
  exclamation_rate: number
  question_rate: number
  ellipsis_rate: number
  contraction_rate: number
  filler_rate: number
  lowercase_ratio: number
  first_person_rate: number
  hedging_rate: number
  profanity_rate: number
  sample_word_count: number
}

export interface Profile {
  id: number
  user_id: number
  display_name: string
  bio: string
  big_five: BigFive
  style_metrics: StyleMetrics
  style_rules: string[]
  signature_phrases: string[]
  values: string[]
  interests: string[]
  communication_dos: string[]
  communication_donts: string[]
  sample_word_count: number
  updated_at: string
}

export interface QuestionnaireItem {
  id: string
  trait: keyof BigFive
  text: string
  reverse_scored: boolean
}

export interface Questionnaire {
  items: QuestionnaireItem[]
  scale: { value: number; label: string }[]
}

export interface WritingSample {
  id: number
  label: string
  content: string
  word_count: number
  created_at: string
}

export interface Memory {
  id: number
  kind: MemoryKind
  source: MemorySource
  content: string
  summary: string
  importance: number
  valence: number
  dominant_emotion: Emotion
  tags: string[]
  entities: string[]
  parent_ids: number[]
  access_count: number
  last_accessed_at: string | null
  occurred_at: string
  created_at: string
  is_archived: boolean
}

export interface ScoredMemory {
  memory: Memory
  score: number
  semantic: number
  recency: number
  importance: number
  keyword: number
}

export interface MemoryStats {
  total: number
  by_kind: Record<string, number>
  archived: number
  avg_importance: number
  top_tags: [string, number][]
  top_entities: [string, number][]
  newest_at: string | null
  oldest_at: string | null
}

export interface Conversation {
  id: number
  title: string
  message_count: number
  last_message_at: string | null
  is_archived: boolean
  created_at: string
}

export interface ChatMessage {
  id: number
  conversation_id: number
  role: MessageRole
  content: string
  valence: number
  arousal: number
  dominant_emotion: Emotion
  emotion_scores: Record<string, number>
  retrieved_memory_ids: number[]
  created_at: string
}

export interface TwinFeeling {
  mood: number
  energy: number
  rapport: number
  restlessness: number
  dominant_feeling: Emotion
  note: string
}

export interface ChatDebug {
  system_prompt: string
  retrieved: ScoredMemory[]
  provider: string
  model: string
  live: boolean
  input_tokens: number
  output_tokens: number
  latency_ms: number
  memories_created: number
  reflection_triggered: boolean
  exemplars_used: number
  behaviour_rules_used: number
  /** Which sources the twin was allowed to draw on for this turn. */
  intent: 'personal' | 'general' | 'blended'
  intent_reason: string
}

export interface ChatResponse {
  conversation_id: number
  user_message: ChatMessage
  twin_message: ChatMessage
  emotion: {
    valence: number
    arousal: number
    dominant_emotion: Emotion
    emotion_scores: Record<string, number>
    intensity: number
  }
  twin_feeling: TwinFeeling | null
  debug: ChatDebug | null
}

/** Events emitted by `POST /chat/stream`. */
export type StreamEvent =
  | {
      type: 'start'
      conversation_id: number
      user_message_id: number
      emotion: { valence: number; arousal: number; dominant_emotion: Emotion }
      retrieved: number
    }
  | { type: 'delta'; text: string }
  | {
      type: 'done'
      conversation_id: number
      twin_message_id: number
      text: string
      title: string
      latency_ms: number
      memories_created: number
      reflection_triggered: boolean
      twin_feeling: TwinFeeling
    }
  | { type: 'error'; detail: string }

export interface MoodSummary {
  valence: number
  arousal: number
  dominant_emotion: Emotion
  emotion_scores: Record<string, number>
  trend: string
  sample_size: number
}

export interface MoodPoint {
  at: string
  valence: number
  arousal: number
  dominant_emotion: Emotion
}

export interface EmotionTimeline {
  points: MoodPoint[]
  summary: MoodSummary
  distribution: Record<string, number>
}

export interface ActivityPoint {
  date: string
  messages: number
  memories: number
}

export interface Dashboard {
  display_name: string
  big_five: BigFive
  memory_stats: MemoryStats
  mood: MoodSummary
  emotion_distribution: Record<string, number>
  activity: ActivityPoint[]
  conversation_count: number
  message_count: number
  twin_readiness: number
  readiness_notes: string[]
}

export interface MemoryGraph {
  nodes: { id: string; label: string; kind: MemoryKind; importance: number; size: number }[]
  edges: { source: string; target: string; weight: number }[]
}

export interface Recommendation {
  id: number
  category: RecommendationCategory
  title: string
  body: string
  rationale: string
  score: number
  status: RecommendationStatus
  evidence_memory_ids: number[]
  created_at: string
}

export interface Page<T> {
  items: T[]
  total: number
  limit: number
  offset: number
}

export interface Health {
  status: string
  app: string
  environment: string
  database: string
  providers: {
    llm_provider: string
    llm_live: boolean
    llm_model: string
    embedding_provider: string
    embedding_dim: number
  }
}
