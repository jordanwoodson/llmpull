//! The full-screen app.

pub mod app;
mod desktop;
mod theme;
pub mod ui;

#[cfg(test)]
mod tests;

use std::io::IsTerminal;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use llmpull_core::{Context, Error, Provider, Result};
use ratatui::crossterm::event::{self, Event as TerminalEvent, KeyEventKind};
use tokio::sync::mpsc;

use app::{App, Event, TICKS};

pub struct Options {
    /// Made-up runtimes: nothing is remembered between sessions.
    pub demo: bool,
    /// Open on each runtime's catalog with this search.
    pub search: Option<String>,
}

pub async fn run(ctx: Context, providers: Vec<Arc<dyn Provider>>, options: Options) -> Result<()> {
    if !std::io::stdout().is_terminal() {
        return Err(Error::other("llmpull's full-screen view needs a terminal; `llmpull --help` lists the commands that don't"));
    }
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut app = App::new(ctx, providers, tx.clone(), !options.demo);
    if let Some(search) = options.search {
        app.open_search(search);
    }
    app.start();

    // The keyboard is read on its own thread: crossterm's read blocks.
    let stop = Arc::new(AtomicBool::new(false));
    let reader = {
        let (tx, stop) = (tx.clone(), stop.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match event::poll(Duration::from_millis(100)) {
                    Ok(true) => match event::read() {
                        Ok(TerminalEvent::Key(key)) if key.kind == KeyEventKind::Press => {
                            let _ = tx.send(Event::Key(key));
                        }
                        Ok(TerminalEvent::Resize(..)) => {
                            let _ = tx.send(Event::Resize);
                        }
                        Ok(_) => {}
                        Err(_) => break,
                    },
                    Ok(false) => {}
                    Err(_) => break,
                }
            }
        })
    };
    let ticker = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(1000 / TICKS));
        loop {
            interval.tick().await;
            if tx.send(Event::Tick).is_err() {
                break;
            }
        }
    });

    let mut terminal = ratatui::init();
    let result = loop {
        if let Err(error) = terminal.draw(|frame| ui::draw(frame, &mut app)) {
            break Err(Error::Io(error));
        }
        let Some(event) = rx.recv().await else { break Ok(()) };
        app.handle(event);
        // Whatever else is already waiting is applied before drawing again.
        while let Ok(event) = rx.try_recv() {
            app.handle(event);
        }
        if app.quit {
            break Ok(());
        }
    };
    ratatui::restore();
    stop.store(true, Ordering::Relaxed);
    ticker.abort();
    let _ = reader.join();

    // Downloads that were running have been told to stop; give them a moment
    // to tell their runtime, so nothing keeps downloading behind our back.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
    while app.queue.busy() > 0 {
        match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(Event::Queue(event))) => {
                app.queue.handle_quietly(event);
            }
            Ok(Some(_)) => {}
            _ => break,
        }
    }
    result
}
