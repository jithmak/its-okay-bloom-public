// Builds the After Effects finishing look: glow, colour, grain. Sent to After Effects by scripts/ae_look.sh, which fills in SRC (first picture of a folder), OUT, FRAMES, SKIP (pictures to leave out at the start).
(function () {
    var HERE = "@OUT@", SRC = "@SRC@", N = @FRAMES@, SKIP = @SKIP@, FPS = 24, log = [];
    var P = app.project;
    if (P.file || P.numItems) { if (!P.file || P.file.fsName.indexOf(HERE) !== 0) return; for (var k = P.numItems; k > 0; k--) if (P.item(k)) P.item(k).remove(); }   // never touch another project
    function note(s) { log.push(s); }
    function fx(layer, match, vals) {
        try {
            var e = layer.property("ADBE Effect Parade").addProperty(match);
            for (var id in vals) { try { e.property(id).setValue(vals[id]); } catch (x) { var names = []; for (var i = 1; i <= e.numProperties; i++) names.push(e.property(i).name + "=" + e.property(i).matchName); note("BAD " + match + "/" + id + ": " + x.message + " [" + names.join(";") + "]"); } }
        } catch (x) { note("NOFX " + match + ": " + x.message); }
    }
    try {
        P.bitsPerChannel = 16;
        var io = new ImportOptions(new File(SRC)); io.sequence = true; var f = P.importFile(io); f.name = "pictures"; f.mainSource.conformFrameRate = FPS;
        try { f.mainSource.alphaMode = AlphaMode.IGNORE; } catch (x) { note("alpha " + x.message); }
        var c = P.items.addComp("LOOK", 1920, 1080, 1, N / FPS, FPS);
        var b = c.layers.add(f); b.name = "blender"; b.startTime = -SKIP / FPS;
        // glow: only the bright parts, blurred wide and laid over softly
        var g = c.layers.add(f); g.name = "glow"; g.startTime = -SKIP / FPS;
        fx(g, "ADBE Easy Levels2", {"Input Black": 0.62, "Gamma": 0.8});
        fx(g, "ADBE Gaussian Blur 2", {"Blurriness": 110, "Repeat Edge Pixels": 1});
        g.blendingMode = BlendingMode.SCREEN; g.property("ADBE Transform Group").property("ADBE Opacity").setValue(30);
        // colour: a little more depth, cool shadows, warm lights
        var a = c.layers.addSolid([1, 1, 1], "colour", 1920, 1080, 1); a.adjustmentLayer = true;
        fx(a, "ADBE Easy Levels2", {"Gamma": 0.9});
        fx(a, "ADBE Color Balance 2", {"Shadow Red Balance": -4, "Shadow Blue Balance": 5, "Midtone Green Balance": 4, "Highlight Red Balance": 5, "Highlight Green Balance": 2, "Highlight Blue Balance": -5, "Preserve Luminosity": 1});
        fx(a, "ADBE Vibrance", {"Vibrance": 20, "Saturation": 3});
        // grain: fine, moving, soft; follows the light, so black stays black
        var s = c.layers.addSolid([0.5, 0.5, 0.5], "grain", 1920, 1080, 1);
        fx(s, "ADBE Noise2", {"Amount of Noise": 16, "Noise Type": 0});
        fx(s, "ADBE Gaussian Blur 2", {"Blurriness": 1.2, "Repeat Edge Pixels": 1});
        s.blendingMode = BlendingMode.OVERLAY; s.property("ADBE Transform Group").property("ADBE Opacity").setValue(34);
        var d = c.layers.addSolid([1, 1, 1], "dither", 1920, 1080, 1); d.adjustmentLayer = true;   // hides stripes in the dark
        fx(d, "ADBE Noise2", {"Amount of Noise": 0.8, "Noise Type": 0});
        var q = P.renderQueue.items.add(c), om = q.outputModule(1); note("TEMPLATES " + om.templates.join(",")); q.remove();
        note("source " + f.duration * FPS + " pictures");
    } catch (x) { note("ERROR line " + x.line + ": " + x.message); }
    var n = P.items.addFolder("log"); n.comment = "LOGSTART " + log.join(" || ") + " LOGEND";
    P.save(new File(HERE + "/look.aep"));
})();
