/**
 * Preload script — exposes safe IPC bridge to renderer.
 */
const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('aura', {
  // Send messages to main process
  toggleChat: () => ipcRenderer.send('toggle-chat'),
  toCompanion: (data) => ipcRenderer.send('to-companion', data),
  toChat: (data) => ipcRenderer.send('to-chat', data),

  // Receive messages from main process
  onMessage: (callback) => {
    ipcRenderer.on('from-main', (_, data) => callback(data));
  },

  // Screen capture
  captureScreen: () => ipcRenderer.invoke('capture-screen'),
});
