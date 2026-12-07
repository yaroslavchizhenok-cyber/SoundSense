import { Outlet } from 'react-router-dom'

export function WorkspaceLayout() {
  return (
    <main className="app-shell">
      <header className="mobile-brand">
        <img src="/logo.svg" alt="" width={33} height={33} />
        <span className="brand-wordmark">Sound<span>Sense</span></span>
      </header>
      <section className="workspace">
        <header className="topbar">
          <div className="topbar-brand">
            <img className="topbar-logo" src="/logo.svg" alt="" width={44} height={32} />
            <span className="brand-wordmark">Sound<span>Sense</span></span>
          </div>
          <div className="topbar-title">
            <p className="eyebrow">YOUR PERSONAL SOUND SPACE</p>
            <h1>Sound monitor</h1>
          </div>
        </header>
        <div className="content-grid"><Outlet /></div>
        <footer className="workspace-footer"><span>SoundSense <b>·</b> Sound awareness, made simple</span><span><i/>Private by design</span></footer>
      </section>
    </main>
  )
}