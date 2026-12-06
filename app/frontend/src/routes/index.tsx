import { createBrowserRouter, Navigate } from 'react-router-dom'
import { WorkspaceLayout } from '../layouts/WorkspaceLayout'
import { SoundMonitorPage } from '../pages/SoundMonitorPage'

export const router = createBrowserRouter([
  {
    element: <WorkspaceLayout />,
    children: [
      { index: true, element: <SoundMonitorPage /> },
      { path: 'monitor', element: <SoundMonitorPage /> },
      { path: '*', element: <Navigate to="/" replace /> },
    ],
  },
])
