/* The built-in Aura character. Uses the standard mood videos in assets/videos.
   A DLC pack looks exactly like this but points videoDir at its own folder and
   (optionally) overrides name / palette / greeting / voice / persona. */
window.AuraPacks && window.AuraPacks.register({
  id: 'default',
  name: 'AURA',
  videoDir: 'videos',            // → frontend/assets/videos/<mood>.mp4
  greeting: '',
  // moods, palette, voice, persona all fall back to the built-in defaults.
});
