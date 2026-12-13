// Set REPORT_FOLDER_ID in private Apps Script properties, never in source.
function validReport(p) {
  function exact(obj, keys) {
    return obj && typeof obj === "object" && !Array.isArray(obj) &&
      Object.keys(obj).sort().join(" ") === keys;
  }
  if (exact(p, "delivery id results version")) {
    const d=p.delivery;
    if (!exact(d, "delivered mean_ms network retries server slow timeout unconfirmed") ||
        !Object.values(d).every(v => Number.isSafeInteger(v) && v >= 0 && v <= 3600000))
      return false;
    const n=d.delivered+d.network+d.server+d.timeout+d.unconfirmed;
    if (n < 1 || n > 64 || d.retries > n || d.slow > n) return false;
  } else if (!exact(p, "id results version")) return false;
  return typeof p.version === "string" && /^[0-9]{1,5}\.[0-9]{1,5}\.[0-9]{1,5}$/.test(p.version) &&
    typeof p.id === "string" && /^[a-f0-9]{32}$/.test(p.id) &&
    Array.isArray(p.results) && p.results.length > 0 && p.results.length <= 64 &&
    p.results.every(r =>
      exact(r, "attempts backend device kernel n rejected strategy us width") &&
      ["vk","cl","vulkan","opencl"].includes(r.backend) &&
      typeof r.device === "string" && /^[a-z0-9 ._()+:-]{1,140}$/i.test(r.device) &&
      ["custom","energy","blocksum","add","square","negative","fused"].includes(r.kernel) &&
      [65536,131071,262144,1048576].includes(r.n) &&
      ["search","optimized","subgroup","baseline"].includes(r.strategy) &&
      [32,64,128].includes(r.width) &&
      (r.us === null || (Number.isFinite(r.us) && r.us > 0 && r.us < 1e10)) &&
      Number.isSafeInteger(r.attempts) && r.attempts > 0 && r.attempts <= 10000 &&
      Number.isSafeInteger(r.rejected) && r.rejected >= 0 && r.rejected <= r.attempts
    );
}

function doPost(e) {
  const reply = s => ContentService.createTextOutput(s);
  try {
    if (!e.postData || e.postData.type !== "application/json" ||
        e.postData.contents.length > 32000) return reply("INVALID");
    const p = JSON.parse(e.postData.contents);
    if (!validReport(p)) return reply("INVALID");
    const props = PropertiesService.getScriptProperties();
    const id = props.getProperty("REPORT_FOLDER_ID");
    if (!id) return reply("OFFLINE");
    const lock = LockService.getScriptLock();
    if (!lock.tryLock(1500)) return reply("BUSY");
    try {
      const folder = DriveApp.getFolderById(id);
      const name = p.id + ".json";
      if (folder.getFilesByName(name).hasNext()) return reply("OK");
      const day = new Date().toISOString().slice(0,10);
      const count = props.getProperty("day") === day ? Number(props.getProperty("count")) : 0;
      if (count >= 500) return reply("BUSY");
      props.setProperties({day: day, count: String(count+1)});
      folder.createFile(name, JSON.stringify(p), "application/json");
      return reply("OK");
    } finally {
      lock.releaseLock();
    }
  } catch (_) {
    return reply("ERROR");
  }
}
