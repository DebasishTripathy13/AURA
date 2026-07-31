/* Installed character packs. Add a line here for each installed DLC pack.
   `active` is the default; the user's runtime choice (localStorage) wins. */
window.AuraPacks && window.AuraPacks.setIndex({
  active: 'default',
  installed: [
    { id: 'default', name: 'Aura' },
    { id: 'rose', name: 'Rose (VRM)' },   // open-source CC0 VRM avatar (ToxSam/100Avatars)
  ],
});
