/**
 * Aura — Electron main process
 * Creates two windows: the always-on-top 3D companion and the chat panel.
 */

const { app, BrowserWindow, ipcMain, screen, Tray, Menu, globalShortcut, desktopCapturer } = require('electron');
const path = require('path');

let companionWindow = null;
let chatWindow = null;
let tray = null;

const BACKEND_URL = 'ws://127.0.0.1:8765/ws';

function createCompanionWindow() {
  const { width, height } = screen.getPrimaryDisplay().workAreaSize;

  companionWindow = new BrowserWindow({
    width: 280,
    height: 420,
    x: width - 310,
    y: height - 460,
    frame: false,
    transparent: false,
    alwaysOnTop: true,
    resizable: false,
    skipTaskbar: true,
    hasShadow: true,
    backgroundColor: '#0a0a12',
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
      preload: path.join(__dirname, 'preload.js'),
    },
  });

  companionWindow.loadFile(path.join(__dirname, 'companion', 'index.html'));
  companionWindow.setIgnoreMouseEvents(false);
  // Allow click-through on transparent areas
  companionWindow.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
}

function createChatWindow() {
  const { width, height } = screen.getPrimaryDisplay().workAreaSize;

  chatWindow = new BrowserWindow({
    width: 420,
    height: 650,
    x: width - 750,
    y: height - 700,
    frame: false,
    transparent: false,
    alwaysOnTop: true,
    resizable: true,
    minWidth: 350,
    minHeight: 400,
    show: false,
    backgroundColor: '#1a1a2e',
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
      preload: path.join(__dirname, 'preload.js'),
    },
  });

  chatWindow.loadFile(path.join(__dirname, 'chat', 'index.html'));

  chatWindow.on('close', (e) => {
    e.preventDefault();
    chatWindow.hide();
  });

  // Reload on renderer crash instead of disappearing
  chatWindow.webContents.on('render-process-gone', (_, details) => {
    console.error('[Chat] Renderer crashed:', details.reason, details.exitCode);
    chatWindow.reload();
  });

  chatWindow.webContents.on('unresponsive', () => {
    console.error('[Chat] Renderer unresponsive — reloading');
    chatWindow.reload();
  });
}

function createTray() {
  // Use a simple tray (works without icon file)
  tray = new Tray(path.join(__dirname, 'assets', 'tray-icon.png'));
  const contextMenu = Menu.buildFromTemplate([
    { label: 'Show Chat', click: () => chatWindow?.show() },
    { label: 'Hide Chat', click: () => chatWindow?.hide() },
    { type: 'separator' },
    {
      label: 'Quit Aura',
      click: () => {
        app.isQuitting = true;
        app.quit();
      },
    },
  ]);
  tray.setToolTip('Aura — AI Companion');
  tray.setContextMenu(contextMenu);
  tray.on('click', () => {
    if (chatWindow?.isVisible()) {
      chatWindow.hide();
    } else {
      chatWindow?.show();
    }
  });
}

// ── IPC Handlers ─────────────────────────────────────────────────────────────

// Toggle chat panel from companion window
ipcMain.on('toggle-chat', () => {
  if (chatWindow?.isVisible()) {
    chatWindow.hide();
  } else {
    chatWindow?.show();
    chatWindow?.focus();
  }
});

// Forward messages between windows
ipcMain.on('to-companion', (_, data) => {
  companionWindow?.webContents.send('from-main', data);
});

ipcMain.on('to-chat', (_, data) => {
  chatWindow?.webContents.send('from-main', data);
});

// Screen capture via desktopCapturer
ipcMain.handle('capture-screen', async () => {
  try {
    const sources = await desktopCapturer.getSources({
      types: ['screen'],
      thumbnailSize: { width: 1280, height: 720 },
    });
    if (sources.length > 0) {
      const thumbnail = sources[0].thumbnail;
      return thumbnail.toJPEG(70).toString('base64');
    }
    return null;
  } catch (e) {
    console.error('Screen capture failed:', e);
    return null;
  }
});

// ── App lifecycle ────────────────────────────────────────────────────────────

// Allow audio playback without requiring a prior user gesture
app.commandLine.appendSwitch('autoplay-policy', 'no-user-gesture-required');

app.whenReady().then(() => {
  createCompanionWindow();
  createChatWindow();

  // Create a 1px tray icon programmatically if none exists
  try {
    createTray();
  } catch (e) {
    console.warn('Tray creation failed (icon missing?):', e.message);
  }

  // Global shortcut to toggle chat
  globalShortcut.register('CommandOrControl+Shift+A', () => {
    if (chatWindow?.isVisible()) {
      chatWindow.hide();
    } else {
      chatWindow?.show();
      chatWindow?.focus();
    }
  });

  console.log('✨ Aura is ready! Press Ctrl+Shift+A to toggle chat.');
});

app.on('will-quit', () => {
  globalShortcut.unregisterAll();
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});
