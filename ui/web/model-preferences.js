// The sampling storage entry used to apply to every model. Keep its original
// values as the fallback for models the user has not customized yet.
(function (root) {
  "use strict";
  const localKeys = ["temperature", "top_p", "top_k", "samplingMode", "thinkingBudget", "max", "seed", "proofread"];
  function pick(source, keys) {
    return Object.fromEntries(keys.filter(key => Object.hasOwn(source, key)).map(key => [key, source[key]]));
  }
  function create(initial, defaults) {
    const commonKeys = Object.keys(defaults).filter(key => key !== "thinkingByModel" && !localKeys.includes(key));
    const base = {samplingMode: "model", ...defaults, ...initial};
    const inherited = pick(base, localKeys);
    let common = pick(base, commonKeys);
    let thinkingByModel = {...base.thinkingByModel};
    // Keep only editable sampling fields, including when re-saving an older profile.
    let modelPreferences = Object.fromEntries(Object.entries(base.modelPreferences || {})
      .map(([id, profile]) => [id, pick(profile || {}, localKeys)]));
    const valid = id => typeof id === "string" && id.trim() && id !== "strata";
    function forModel(id) {
      const profile = valid(id) && Object.hasOwn(modelPreferences, id) ? modelPreferences[id] : null;
      return {...common, ...inherited, ...pick(profile || {}, localKeys), thinkingByModel: {...thinkingByModel}};
    }
    function saveCommon(settings) {
      common = {...common, ...pick(settings, commonKeys)};
      return {...common, ...inherited, thinkingByModel, modelPreferences};
    }
    function save(id, settings) {
      if (valid(id)) {
        const profile = {...pick(forModel(id), localKeys), ...pick(settings, localKeys)};
        modelPreferences = {...modelPreferences, [id]: profile};
        // A reset may contain an empty choices map. Only reset this model.
        if (settings.thinkingByModel) {
          thinkingByModel = {...thinkingByModel};
          if (Object.hasOwn(settings.thinkingByModel, id)) thinkingByModel[id] = settings.thinkingByModel[id];
          else delete thinkingByModel[id];
        }
      }
      return saveCommon(settings);
    }
    return {forModel, save, saveCommon};
  }
  root.StrataModelPreferences = Object.freeze({create});
  if (typeof module !== "undefined" && module.exports) module.exports = root.StrataModelPreferences;
})(globalThis);
