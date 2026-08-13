import { Navigate, Route, Routes } from 'react-router-dom'
import { useAuth } from '@/context/AuthContext'
import { Layout } from '@/components/Layout'
import { Spinner } from '@/components/ui'
import { AuthPage } from '@/pages/AuthPage'
import { ChatPage } from '@/pages/ChatPage'
import { DashboardPage } from '@/pages/DashboardPage'
import { MemoriesPage } from '@/pages/MemoriesPage'
import { OnboardingPage } from '@/pages/OnboardingPage'
import { PersonalityPage } from '@/pages/PersonalityPage'

export function App() {
  const { user, loading } = useAuth()

  if (loading) {
    return (
      <div className="auth-screen">
        <Spinner label="Waking your twin…" />
      </div>
    )
  }

  if (!user) {
    return (
      <Routes>
        <Route path="*" element={<AuthPage />} />
      </Routes>
    )
  }

  // A twin with no profile has nothing to imitate, so onboarding is a wall
  // rather than a dismissible prompt.
  if (!user.onboarded_at) {
    return (
      <Routes>
        <Route path="/onboarding" element={<OnboardingPage />} />
        <Route path="*" element={<Navigate to="/onboarding" replace />} />
      </Routes>
    )
  }

  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/chat" element={<ChatPage />} />
        <Route path="/memories" element={<MemoriesPage />} />
        <Route path="/dashboard" element={<DashboardPage />} />
        <Route path="/personality" element={<PersonalityPage />} />
      </Route>
      <Route path="*" element={<Navigate to="/chat" replace />} />
    </Routes>
  )
}
