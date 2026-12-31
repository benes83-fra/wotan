package capi

// Hand-written wrappers of plot's drawing layer, beside gen_plot.odin (the
// charts and the plain raster calls): axes laid out for an image, coverage
// buffers for anti-aliased shapes, text in the embedded fonts, pixels, and
// PNG files in memory.

import "base:runtime"
import "core:strings"
import wplot "../wotan/plot"

// ---------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------

@(private = "file")
_new_bytes :: proc(b: []u8, out: ^^Array_U8) -> Status {
	out^ = new_clone(Array_U8{b})
	return .Ok
}

// Fills the whole image with one colour (a new image is transparent black)
@(export, link_name = "wotan_plot_image_clear")
wotan_plot_image_clear :: proc "c" (img: ^Plot_Image, r, g, b, a: u8) -> Status {
	context = _context()
	_clear_error()
	if img == nil {return _fail(.Invalid_Argument, "wotan_plot_image_clear: img is NULL")}
	wplot.image_clear(&img.value, r, g, b, a)
	return .Ok
}

// The pixels: 4 bytes (red, green, blue, alpha) each, row by row from the
// top left, 4 x width x height in all. Borrowed until the image is freed;
// later drawing shows in it.
@(export, link_name = "wotan_plot_image_get_pixels")
wotan_plot_image_get_pixels :: proc "c" (h: ^Plot_Image, out_len: ^i64) -> [^]u8 {
	if out_len != nil {out_len^ = 0 if h == nil else i64(len(h.value.pixels))}
	if h == nil {return nil}
	return raw_data(h.value.pixels)
}

// Copies pixels (the layout of wotan_plot_image_get_pixels) into the image;
// pixels_len must be 4 x width x height
@(export, link_name = "wotan_plot_image_set_pixels")
wotan_plot_image_set_pixels :: proc "c" (img: ^Plot_Image, pixels: [^]u8, pixels_len: i64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_plot_image_set_pixels"
	if img == nil {return _fail_in(.Invalid_Argument, fn, "img is NULL")}
	p, ok := _slice(pixels, pixels_len)
	if !ok || len(p) != len(img.value.pixels) {return _fail_in(.Invalid_Argument, fn, "needs 4 x width x height bytes")}
	copy(img.value.pixels, p)
	return .Ok
}

// Alpha-blends a colour at coverage a (0 .. 1) onto a pixel; outside the
// image nothing happens
@(export, link_name = "wotan_plot_blend_pixel")
wotan_plot_blend_pixel :: proc "c" (img: ^Plot_Image, x, y: i64, c_r, c_g, c_b, c_a: u8, a: f64) -> Status {
	context = _context()
	_clear_error()
	if img == nil {return _fail(.Invalid_Argument, "wotan_plot_blend_pixel: img is NULL")}
	if !(a >= 0) {return _fail(.Invalid_Argument, "wotan_plot_blend_pixel: a is negative or NaN")}
	wplot.blend_pixel(&img.value, int(x), int(y), {c_r, c_g, c_b, c_a}, f32(a))
	return .Ok
}

// The image as the bytes of a PNG file: what wotan_plot_image_save_png
// writes, for a web response or a user interface. Free them with
// wotan_array_u8_free.
@(export, link_name = "wotan_plot_image_encode_png")
wotan_plot_image_encode_png :: proc "c" (img: ^Plot_Image, out: ^^Array_U8) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	if out != nil {out^ = nil}
	if img == nil || out == nil {return _fail(.Invalid_Argument, "wotan_plot_image_encode_png: img or out is NULL")}
	return _new_bytes(wplot.image_encode_png(&img.value), out)
}

// ---------------------------------------------------------------------------
// Text
// ---------------------------------------------------------------------------

// Where x lies in a text
Plot_H_Align :: enum i32 {
	Left   = 0,
	Center = 1,
	Right  = 2,
}
#assert(len(Plot_H_Align) == len(wplot.H_Align))

// Where y lies in a text
Plot_V_Align :: enum i32 {
	Top    = 0, // the top of the line box
	Middle = 1, // the vertical centre of capital letters and digits
	Bottom = 2, // the bottom of the line box
}
#assert(len(Plot_V_Align) == len(wplot.V_Align))

// The embedded font nearest to a requested size, in pixels
Plot_Font_Metrics :: struct {
	size:        i64, // of the font found
	bold:        i32,
	ascent:      i64, // line box top to baseline
	descent:     i64, // baseline to line box bottom
	cap_top:     i64, // top and bottom of capital letters, from the line box top
	cap_bot:     i64,
	line_height: i64, // ascent + descent
	n_glyphs:    i64,
}

// The font wotan_plot_draw_string uses for size_px and bold (the nearest of
// the embedded sizes)
@(export, link_name = "wotan_plot_font_get")
wotan_plot_font_get :: proc "c" (size_px: i64, bold: i32, out: ^Plot_Font_Metrics) -> Status {
	context = _context()
	_clear_error()
	if out == nil {return _fail(.Invalid_Argument, "wotan_plot_font_get: out is NULL")}
	f := wplot.font_get(int(size_px), bold != 0)
	out^ = {i64(f.size), i32(f.bold), i64(f.ascent), i64(f.descent), i64(f.cap_top), i64(f.cap_bot), i64(wplot.line_height(f)), i64(f.n)}
	return .Ok
}

// One character of a font: a w x h mask at (x_off, y_off) from the pen
// position and the line box top
Plot_Glyph :: struct {
	advance: f64, // pen movement in pixels
	x_off:   i64,
	y_off:   i64,
	w:       i64,
	h:       i64,
}

// The character with a Unicode code point in the font for size_px and bold.
// out_pixels (NULL: not wanted) points to its w x h coverage bytes (0 .. 255,
// row by row), which stay valid. Failed: the font does not have it (texts
// show "?").
@(export, link_name = "wotan_plot_font_glyph")
wotan_plot_font_glyph :: proc "c" (size_px: i64, bold: i32, code_point: i32, out: ^Plot_Glyph, out_pixels: ^[^]u8) -> Status {
	context = _context()
	_clear_error()
	if out_pixels != nil {out_pixels^ = nil}
	if out == nil {return _fail(.Invalid_Argument, "wotan_plot_font_glyph: out is NULL")}
	g, ok := wplot.font_glyph(wplot.font_get(int(size_px), bold != 0), rune(code_point))
	if !ok {return _fail(.Failed, "wotan_plot_font_glyph: the font does not have this character")}
	out^ = {g.advance, i64(g.x_off), i64(g.y_off), i64(g.w), i64(g.h)}
	if out_pixels != nil {out_pixels^ = raw_data(g.pixels)}
	return .Ok
}

// The width of a UTF-8 text in pixels
@(export, link_name = "wotan_plot_text_width")
wotan_plot_text_width :: proc "c" (size_px: i64, bold: i32, text: cstring, out_width: ^f64) -> Status {
	context = _context()
	_clear_error()
	if text == nil || out_width == nil {return _fail(.Invalid_Argument, "wotan_plot_text_width: text or out_width is NULL")}
	out_width^ = wplot.text_width(wplot.font_get(int(size_px), bold != 0), string(text))
	return .Ok
}

// Draws a UTF-8 text with its anchor at (x, y); out_width (NULL: not
// wanted) receives its width
@(export, link_name = "wotan_plot_draw_string")
wotan_plot_draw_string :: proc "c" (
	img: ^Plot_Image,
	size_px: i64,
	bold: i32,
	x, y: f64,
	text: cstring,
	c_r, c_g, c_b, c_a: u8,
	h_align: Plot_H_Align,
	v_align: Plot_V_Align,
	out_width: ^f64,
) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_plot_draw_string"
	if img == nil || text == nil {return _fail_in(.Invalid_Argument, fn, "img or text is NULL")}
	if h_align < min(Plot_H_Align) || h_align > max(Plot_H_Align) {return _fail_in(.Invalid_Argument, fn, "h_align is not a valid plot_h_align")}
	if v_align < min(Plot_V_Align) || v_align > max(Plot_V_Align) {return _fail_in(.Invalid_Argument, fn, "v_align is not a valid plot_v_align")}
	if !_plot_near(x) || !_plot_near(y) {return _fail_in(.Invalid_Argument, fn, FAR)}
	w := wplot.draw_string(&img.value, wplot.font_get(int(size_px), bold != 0), x, y, string(text), {c_r, c_g, c_b, c_a}, wplot.H_Align(h_align), wplot.V_Align(v_align))
	if out_width != nil {out_width^ = w}
	return .Ok
}

// Draws a UTF-8 text turned 90 degrees counter-clockwise (it reads from
// bottom to top), centred on (cx, cy)
@(export, link_name = "wotan_plot_draw_string_vertical")
wotan_plot_draw_string_vertical :: proc "c" (img: ^Plot_Image, size_px: i64, bold: i32, cx, cy: f64, text: cstring, c_r, c_g, c_b, c_a: u8) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_plot_draw_string_vertical"
	if img == nil || text == nil {return _fail_in(.Invalid_Argument, fn, "img or text is NULL")}
	if !_plot_near(cx) || !_plot_near(cy) {return _fail_in(.Invalid_Argument, fn, FAR)}
	wplot.draw_string_vertical(&img.value, wplot.font_get(int(size_px), bold != 0), cx, cy, string(text), {c_r, c_g, c_b, c_a})
	return .Ok
}

// Draws one ASCII character, its line box's top left corner at (x, y), in
// the font size of scale (1 small .. 5 large)
@(export, link_name = "wotan_plot_draw_char")
wotan_plot_draw_char :: proc "c" (img: ^Plot_Image, x, y: i64, ch: u8, scale: i64, c_r, c_g, c_b, c_a: u8) -> Status {
	context = _context()
	_clear_error()
	if img == nil {return _fail(.Invalid_Argument, "wotan_plot_draw_char: img is NULL")}
	wplot.draw_char(&img.value, int(x), int(y), ch, int(scale), {c_r, c_g, c_b, c_a})
	return .Ok
}

@(private = "file")
FAR :: "a position is NaN or beyond 1e9 pixels"

// a pixel position that converts to an integer
@(private = "file")
_plot_near :: proc(v: f64) -> bool {return abs(v) <= 1e9}

// ---------------------------------------------------------------------------
// Axes
// ---------------------------------------------------------------------------

// Options of wotan_plot_axes_setup: zero the struct and set struct_size (or
// call wotan_plot_axes_options_init); a zero field is the default
Plot_Axes_Options :: struct {
	struct_size:      i64,
	pad_frac:         f64, // padding around the data as a fraction of the range (0 = 0.03)
	y_from_zero:      i32, // for bars: include 0, no padding on that side
	x_exact:          i32, // no padding in x
	x_categories:     [^]cstring, // a categorical x axis with these names at 0, 1, ...
	x_categories_len: i64,
}

// Sets the options to their defaults (zero) and struct_size.
@(export, link_name = "wotan_plot_axes_options_init")
wotan_plot_axes_options_init :: proc "c" (out: ^Plot_Axes_Options) {
	if out == nil {return}
	out^ = {}
	out.struct_size = size_of(Plot_Axes_Options)
}

// Axes laid out for images of one size: the plot box, the data limits, the
// ticks and their labels, and the config's texts and colours. They do not
// keep the image: each drawing call takes one of the size they were laid out
// for. Read them with the wotan_plot_axes_get_... functions, free them with
// wotan_plot_axes_free.
Plot_Axes :: struct {
	value:         wplot.Axes, // owns its slices and texts; img is nil between calls
	width, height: int,
}

// The layout of axes, in pixels of the image and data units
Plot_Axes_Layout :: struct {
	width:        i64, // of the image
	height:       i64,
	left:         i64, // the frame around the plot box
	top:          i64,
	right:        i64,
	bottom:       i64,
	xmin:         f64, // the data limits at the frame (padding included)
	xmax:         f64,
	ymin:         f64,
	ymax:         f64,
	font_size:    i64, // of the labels
	pad:          i64, // space between texts
	tick_len:     i64,
	vertical_cat: i32, // the category names are turned
}

@(private = "file")
_clone_strings :: proc(v: []string) -> []string {
	out := make([]string, len(v))
	for s, i in v {out[i] = strings.clone(s)}
	return out
}

@(private = "file")
_delete_strings :: proc(v: []string) {
	for s in v {delete(s)}
	delete(v)
}

@(private = "file")
_clone_f64 :: proc(v: []f64) -> []f64 {
	out := make([]f64, len(v))
	copy(out, v)
	return out
}

// Lays out axes for img from a config (NULL = the defaults; its width and
// height are not used) and the range of the data: nice ticks, their labels
// and margins that fit them. An empty, reversed or non-finite range becomes
// 0 .. 1, and a single value gets some room. opts NULL = the defaults.
@(export, link_name = "wotan_plot_axes_setup")
wotan_plot_axes_setup :: proc "c" (
	img: ^Plot_Image,
	cfg: ^Plot_PlotConfig,
	xmin, xmax, ymin, ymax: f64,
	opts: ^Plot_Axes_Options,
	out: ^^Plot_Axes,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_plot_axes_setup"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	if img == nil {return _fail_in(.Invalid_Argument, fn, "img is NULL")}
	config, msg := _plot_plotconfig_in(cfg)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	m, m_ok := _read_options(opts, Plot_Axes_Options)
	if !m_ok {return _fail_in(.Invalid_Argument, fn, "struct_size of the options is not set")}
	cats, c_ok := _strings(m.x_categories, m.x_categories_len)
	if !c_ok {return _fail_in(.Invalid_Argument, fn, "options.x_categories is NULL or its length is negative")}
	if !(m.pad_frac >= 0 && m.pad_frac <= 1e6) {return _fail_in(.Invalid_Argument, fn, "options.pad_frac is not in 0 .. 1e6")}

	ax := wplot.axes_setup(&img.value, config, xmin, xmax, ymin, ymax, {m.pad_frac, m.y_from_zero != 0, m.x_exact != 0, cats})
	h := new(Plot_Axes)
	h.width, h.height = img.value.width, img.value.height
	ax.img = nil
	ax.xticks, ax.yticks = _clone_f64(ax.xticks), _clone_f64(ax.yticks)
	ax.xlabels, ax.ylabels = _clone_strings(ax.xlabels), _clone_strings(ax.ylabels)
	ax.categories = _clone_strings(ax.categories)
	ax.xoffset, ax.yoffset = strings.clone(ax.xoffset), strings.clone(ax.yoffset)
	ax.cfg.title = strings.clone(ax.cfg.title)
	ax.cfg.x_label, ax.cfg.y_label = strings.clone(ax.cfg.x_label), strings.clone(ax.cfg.y_label)
	h.value = ax
	out^ = h
	return .Ok
}

// Frees the axes (NULL is ignored).
@(export, link_name = "wotan_plot_axes_free")
wotan_plot_axes_free :: proc "c" (h: ^Plot_Axes) {
	if h == nil {return}
	context = runtime.default_context()
	ax := &h.value
	delete(ax.xticks)
	delete(ax.yticks)
	_delete_strings(ax.xlabels)
	_delete_strings(ax.ylabels)
	_delete_strings(ax.categories)
	delete(ax.xoffset)
	delete(ax.yoffset)
	delete(ax.cfg.title)
	delete(ax.cfg.x_label)
	delete(ax.cfg.y_label)
	free(h)
}

// The layout; all zero for NULL
@(export, link_name = "wotan_plot_axes_get_layout")
wotan_plot_axes_get_layout :: proc "c" (h: ^Plot_Axes, out: ^Plot_Axes_Layout) {
	if out == nil {return}
	out^ = {}
	if h == nil {return}
	ax := &h.value
	out^ = {
		i64(h.width), i64(h.height), i64(ax.left), i64(ax.top), i64(ax.right), i64(ax.bottom),
		ax.xmin, ax.xmax, ax.ymin, ax.ymax,
		i64(ax.font.size), i64(ax.pad), i64(ax.tick_len), i32(ax.vertical_cat),
	}
}

// The ticks of the x axis and their number (none with categories); borrowed
// until the axes are freed
@(export, link_name = "wotan_plot_axes_get_xticks")
wotan_plot_axes_get_xticks :: proc "c" (h: ^Plot_Axes, out_len: ^i64) -> [^]f64 {
	if out_len != nil {out_len^ = 0 if h == nil else i64(len(h.value.xticks))}
	return nil if h == nil else raw_data(h.value.xticks)
}

// The ticks of the y axis and their number; borrowed until the axes are freed
@(export, link_name = "wotan_plot_axes_get_yticks")
wotan_plot_axes_get_yticks :: proc "c" (h: ^Plot_Axes, out_len: ^i64) -> [^]f64 {
	if out_len != nil {out_len^ = 0 if h == nil else i64(len(h.value.yticks))}
	return nil if h == nil else raw_data(h.value.yticks)
}

// The label of x tick i, copied into buf (see the text convention); -1 for
// NULL or an index out of range. With an offset (wotan_plot_axes_get_xoffset)
// the tick is the label plus the offset.
@(export, link_name = "wotan_plot_axes_get_xlabels")
wotan_plot_axes_get_xlabels :: proc "c" (h: ^Plot_Axes, i: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil || i < 0 || i >= i64(len(h.value.xlabels)) {return -1}
	return _copy_string(h.value.xlabels[i], out_buf, buf_len)
}

// The label of y tick i, as wotan_plot_axes_get_xlabels
@(export, link_name = "wotan_plot_axes_get_ylabels")
wotan_plot_axes_get_ylabels :: proc "c" (h: ^Plot_Axes, i: i64, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil || i < 0 || i >= i64(len(h.value.ylabels)) {return -1}
	return _copy_string(h.value.ylabels[i], out_buf, buf_len)
}

// The offset the x labels leave out ("" = none), copied into buf; -1 for NULL
@(export, link_name = "wotan_plot_axes_get_xoffset")
wotan_plot_axes_get_xoffset :: proc "c" (h: ^Plot_Axes, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil {return -1}
	return _copy_string(h.value.xoffset, out_buf, buf_len)
}

// The offset the y labels leave out ("" = none), copied into buf; -1 for NULL
@(export, link_name = "wotan_plot_axes_get_yoffset")
wotan_plot_axes_get_yoffset :: proc "c" (h: ^Plot_Axes, out_buf: [^]byte, buf_len: i64) -> i64 {
	if h == nil {return -1}
	return _copy_string(h.value.yoffset, out_buf, buf_len)
}

// The pixel of an x value in data units; NaN for NULL
@(export, link_name = "wotan_plot_axes_px")
wotan_plot_axes_px :: proc "c" (ax: ^Plot_Axes, x: f64) -> f64 {
	context = _context()
	return PLOT_NAN if ax == nil else wplot.axes_px(&ax.value, x)
}

// The pixel of a y value in data units; NaN for NULL
@(export, link_name = "wotan_plot_axes_py")
wotan_plot_axes_py :: proc "c" (ax: ^Plot_Axes, y: f64) -> f64 {
	context = _context()
	return PLOT_NAN if ax == nil else wplot.axes_py(&ax.value, y)
}

@(private = "file")
PLOT_NAN: f64 : 0h7ff8_0000_0000_0000

// The pixels of n points in data units, for wotan_plot_cov_polyline; NaN
// stays NaN. The outputs may be the inputs.
@(export, link_name = "wotan_plot_axes_to_pixels")
wotan_plot_axes_to_pixels :: proc "c" (ax: ^Plot_Axes, xs, ys: [^]f64, n: i64, out_px, out_py: [^]f64) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_plot_axes_to_pixels"
	if ax == nil {return _fail_in(.Invalid_Argument, fn, "ax is NULL")}
	if n < 0 || (n > 0 && (xs == nil || ys == nil || out_px == nil || out_py == nil)) {return _fail_in(.Invalid_Argument, fn, "an array is NULL or n is negative")}
	for i in 0 ..< n {
		x, y := xs[i], ys[i] // read both first: the outputs may be the inputs
		out_px[i] = wplot.axes_px(&ax.value, x)
		out_py[i] = wplot.axes_py(&ax.value, y)
	}
	return .Ok
}

// the axes on img, or a message when they do not fit
@(private = "file")
_axes_on :: proc(ax: ^Plot_Axes, img: ^Plot_Image) -> (a: wplot.Axes, msg: string) {
	if ax == nil || img == nil {return {}, "ax or img is NULL"}
	if ax.width != img.value.width || ax.height != img.value.height {return {}, "the axes were laid out for another image size"}
	a = ax.value // a copy: calls on several threads do not meet
	a.img = &img.value
	return a, ""
}

// Draws the grid at the ticks when the config asks for one (show_grid):
// before the data
@(export, link_name = "wotan_plot_axes_draw_grid")
wotan_plot_axes_draw_grid :: proc "c" (ax: ^Plot_Axes, img: ^Plot_Image) -> Status {
	context = _context()
	_clear_error()
	a, msg := _axes_on(ax, img)
	if msg != "" {return _fail_in(.Invalid_Argument, "wotan_plot_axes_draw_grid", msg)}
	wplot.axes_draw_grid(&a)
	return .Ok
}

// Draws the frame, ticks, labels, offsets, axis labels and title: after the
// data
@(export, link_name = "wotan_plot_axes_draw_frame")
wotan_plot_axes_draw_frame :: proc "c" (ax: ^Plot_Axes, img: ^Plot_Image) -> Status {
	context = _context()
	_clear_error()
	a, msg := _axes_on(ax, img)
	if msg != "" {return _fail_in(.Invalid_Argument, "wotan_plot_axes_draw_frame", msg)}
	wplot.axes_draw_frame(&a)
	return .Ok
}

// One line of a legend
Plot_Legend_Entry :: struct {
	label:  cstring,
	color:  Plot_Color,
	style:  Plot_LineStyle,
	marker: i32, // a dot instead of a line sample
}

// Draws a legend in the corner of the plot box that hides the fewest of the
// data points: n_series arrays in data units, series i with pts_len[i]
// points (n_series 0: the top right corner)
@(export, link_name = "wotan_plot_axes_draw_legend")
wotan_plot_axes_draw_legend :: proc "c" (
	ax: ^Plot_Axes,
	img: ^Plot_Image,
	entries: [^]Plot_Legend_Entry,
	entries_len: i64,
	pts_x, pts_y: [^][^]f64,
	pts_len: [^]i64,
	n_series: i64,
) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_plot_axes_draw_legend"
	a, msg := _axes_on(ax, img)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	es, e_ok := _slice(entries, entries_len)
	if !e_ok {return _fail_in(.Invalid_Argument, fn, "entries is NULL or entries_len is negative")}
	xs, x_ok := _slices(pts_x, pts_len, n_series)
	ys, y_ok := _slices(pts_y, pts_len, n_series)
	if !x_ok || !y_ok {return _fail_in(.Invalid_Argument, fn, "a series is NULL or a length is negative")}
	list := make([]wplot.Legend_Entry, len(es), context.temp_allocator)
	for e, i in es {
		if e.style < min(Plot_LineStyle) || e.style > max(Plot_LineStyle) {return _fail_in(.Invalid_Argument, fn, "the style of an entry is not a valid plot_linestyle")}
		list[i] = {string(e.label), {e.color.r, e.color.g, e.color.b, e.color.a}, wplot.LineStyle(e.style), e.marker != 0}
	}
	wplot.axes_draw_legend(&a, list, xs, ys, context.temp_allocator)
	return .Ok
}

// Fills a rectangle given in pixels (use wotan_plot_axes_px and _py), cut to
// the plot box: a bar. A NaN corner draws nothing.
@(export, link_name = "wotan_plot_fill_rect_clipped")
wotan_plot_fill_rect_clipped :: proc "c" (ax: ^Plot_Axes, img: ^Plot_Image, x0, y0, x1, y1: f64, c_r, c_g, c_b, c_a: u8) -> Status {
	context = _context()
	_clear_error()
	a, msg := _axes_on(ax, img)
	if msg != "" {return _fail_in(.Invalid_Argument, "wotan_plot_fill_rect_clipped", msg)}
	wplot.fill_rect_clipped(&a, x0, y0, x1, y1, {c_r, c_g, c_b, c_a})
	return .Ok
}

// ---------------------------------------------------------------------------
// Anti-aliased shapes
// ---------------------------------------------------------------------------

// A coverage buffer over the plot box: shapes of one colour are collected in
// it (the larger coverage counts where they overlap), then drawn at once
// with wotan_plot_cov_flush. Free it with wotan_plot_coverage_free.
Plot_Coverage :: struct {
	value: wplot.Coverage,
}

// A coverage buffer over the plot box of ax, or over an image of width x
// height pixels when ax is NULL (width and height are only read then)
@(export, link_name = "wotan_plot_coverage_new")
wotan_plot_coverage_new :: proc "c" (ax: ^Plot_Axes, width, height: i64, out: ^^Plot_Coverage) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_plot_coverage_new"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	a: wplot.Axes
	if ax != nil {
		a = ax.value
	} else {
		if width < 1 || height < 1 || width > PLOT_MAX_SIDE || height > PLOT_MAX_SIDE {return _fail_in(.Invalid_Argument, fn, "needs axes or 1 <= width, height <= 16384")}
		a.left, a.top, a.right, a.bottom = -1, -1, int(width), int(height)
	}
	out^ = new_clone(Plot_Coverage{wplot.coverage_new(&a, context.allocator)})
	return .Ok
}

// Frees the buffer (NULL is ignored).
@(export, link_name = "wotan_plot_coverage_free")
wotan_plot_coverage_free :: proc "c" (h: ^Plot_Coverage) {
	if h == nil {return}
	context = runtime.default_context()
	wplot.coverage_free(&h.value, context.allocator)
	free(h)
}

// The coverage (0 .. 1) of the buffer's pixels, row by row, and the
// rectangle of the image it covers (each out NULL: not wanted); borrowed
// until the buffer is freed. NULL for NULL.
@(export, link_name = "wotan_plot_coverage_get_values")
wotan_plot_coverage_get_values :: proc "c" (h: ^Plot_Coverage, out_x0, out_y0, out_width, out_height: ^i64) -> [^]f32 {
	cv: wplot.Coverage
	if h != nil {cv = h.value}
	if out_x0 != nil {out_x0^ = i64(cv.x0)}
	if out_y0 != nil {out_y0^ = i64(cv.y0)}
	if out_width != nil {out_width^ = i64(cv.w)}
	if out_height != nil {out_height^ = i64(cv.h)}
	return raw_data(cv.a)
}

// Adds a line from (x0, y0) to (x1, y1) with round ends, hw its half-width,
// in pixels of the image. Non-finite positions add nothing.
@(export, link_name = "wotan_plot_cov_segment")
wotan_plot_cov_segment :: proc "c" (cv: ^Plot_Coverage, x0, y0, x1, y1, hw: f64) -> Status {
	context = _context()
	_clear_error()
	if cv == nil {return _fail(.Invalid_Argument, "wotan_plot_cov_segment: cv is NULL")}
	wplot.cov_segment(&cv.value, x0, y0, x1, y1, hw)
	return .Ok
}

// Adds a disc: a marker of a scatter plot
@(export, link_name = "wotan_plot_cov_disc")
wotan_plot_cov_disc :: proc "c" (cv: ^Plot_Coverage, cx, cy, radius: f64) -> Status {
	context = _context()
	_clear_error()
	if cv == nil {return _fail(.Invalid_Argument, "wotan_plot_cov_disc: cv is NULL")}
	wplot.cov_disc(&cv.value, cx, cy, radius)
	return .Ok
}

// Adds a line through n points in pixels (wotan_plot_axes_to_pixels), hw its
// half-width. A NaN point breaks it, and dashes run on through the corners.
@(export, link_name = "wotan_plot_cov_polyline")
wotan_plot_cov_polyline :: proc "c" (cv: ^Plot_Coverage, px, py: [^]f64, n: i64, hw: f64, style: Plot_LineStyle) -> Status {
	context = _context()
	_clear_error()
	fn :: "wotan_plot_cov_polyline"
	if cv == nil {return _fail_in(.Invalid_Argument, fn, "cv is NULL")}
	x, x_ok := _slice(px, n)
	y, y_ok := _slice(py, n)
	if !x_ok || !y_ok {return _fail_in(.Invalid_Argument, fn, "px or py is NULL or n is negative")}
	if style < min(Plot_LineStyle) || style > max(Plot_LineStyle) {return _fail_in(.Invalid_Argument, fn, "style is not a valid plot_linestyle")}
	wplot.cov_polyline(&cv.value, x, y, hw, wplot.LineStyle(style))
	return .Ok
}

// Draws the collected shapes on the image in one colour and empties the
// buffer
@(export, link_name = "wotan_plot_cov_flush")
wotan_plot_cov_flush :: proc "c" (img: ^Plot_Image, cv: ^Plot_Coverage, c_r, c_g, c_b, c_a: u8) -> Status {
	context = _context()
	_clear_error()
	if img == nil || cv == nil {return _fail(.Invalid_Argument, "wotan_plot_cov_flush: img or cv is NULL")}
	wplot.cov_flush(&img.value, &cv.value, {c_r, c_g, c_b, c_a})
	return .Ok
}

// ---------------------------------------------------------------------------
// Configs and tick labels
// ---------------------------------------------------------------------------

// The config with every zero (or negative) field replaced by its default;
// size an image from its width and height. cfg NULL = all defaults. The
// texts stay the caller's; out may be cfg.
@(export, link_name = "wotan_plot_config_resolve")
wotan_plot_config_resolve :: proc "c" (cfg: ^Plot_PlotConfig, out: ^Plot_PlotConfig) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_plot_config_resolve"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	c, msg := _plot_plotconfig_in(cfg)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	m, _ := _read_options(cfg, Plot_PlotConfig)
	r := wplot.config_resolve(c)
	out^ = {
		struct_size   = size_of(Plot_PlotConfig),
		width         = i64(r.width),
		height        = i64(r.height),
		margin_left   = i64(r.margin_left),
		margin_right  = i64(r.margin_right),
		margin_top    = i64(r.margin_top),
		margin_bottom = i64(r.margin_bottom),
		point_color   = _plot_color(r.point_color),
		bar_color     = _plot_color(r.bar_color),
		axis_color    = _plot_color(r.axis_color),
		bg_color      = _plot_color(r.bg_color),
		font_scale    = i64(r.font_scale),
		title         = m.title,
		x_label       = m.x_label,
		y_label       = m.y_label,
		line_style    = Plot_LineStyle(r.line_style),
		show_grid     = i32(r.show_grid),
		grid_color    = _plot_color(r.grid_color),
		font_size     = i64(r.font_size),
		line_width    = r.line_width,
	}
	return .Ok
}

// The labels of ticks that are step apart (wotan_plot_nice_ticks gives
// both), with the decimals the step needs; scientific for very large or
// small ticks
@(export, link_name = "wotan_plot_format_ticks")
wotan_plot_format_ticks :: proc "c" (ticks: [^]f64, ticks_len: i64, step: f64, out_labels: ^^String_List) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_plot_format_ticks"
	if out_labels == nil {return _fail_in(.Invalid_Argument, fn, "out_labels is NULL")}
	out_labels^ = nil
	t, msg := _ticks_in(ticks, ticks_len, step)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	out_labels^ = new_clone(String_List{_clone_strings(wplot.format_ticks(t, step))})
	return .Ok
}

// As wotan_plot_format_ticks, with a common offset taken out of ticks that
// share many leading digits (matplotlib's rule): tick = label + offset.
// out_offset (0 = none) and out_offset_text ("" = none, else "+1000") may be
// NULL.
@(export, link_name = "wotan_plot_format_ticks_offset")
wotan_plot_format_ticks_offset :: proc "c" (ticks: [^]f64, ticks_len: i64, step: f64, out_labels: ^^String_List, out_offset: ^f64, out_offset_text: [^]byte, offset_text_len: i64) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_plot_format_ticks_offset"
	if out_labels == nil {return _fail_in(.Invalid_Argument, fn, "out_labels is NULL")}
	out_labels^ = nil
	t, msg := _ticks_in(ticks, ticks_len, step)
	if msg != "" {return _fail_in(.Invalid_Argument, fn, msg)}
	labels, offset, text := wplot.format_ticks_offset(t, step)
	out_labels^ = new_clone(String_List{_clone_strings(labels)})
	if out_offset != nil {out_offset^ = offset}
	_copy_string(text, out_offset_text, offset_text_len)
	return .Ok
}

@(private = "file")
_ticks_in :: proc(ticks: [^]f64, n: i64, step: f64) -> (t: []f64, msg: string) {
	s, ok := _slice(ticks, n)
	if !ok {return nil, "ticks is NULL or ticks_len is negative"}
	if !(step > 0 && step <= max(f64)) {return nil, "step is not positive and finite"}
	for v in s {if !(abs(v) <= max(f64)) {return nil, "a tick is not finite"}}
	return s, ""
}

// ---------------------------------------------------------------------------
// The PNG encoder's parts
// ---------------------------------------------------------------------------

// The CRC-32 of data after earlier data with the CRC crc (0 at the start)
@(export, link_name = "wotan_plot_crc32_update")
wotan_plot_crc32_update :: proc "c" (crc: u32, data: [^]u8, data_len: i64, out_crc: ^u32) -> Status {
	context = _context()
	_clear_error()
	d, ok := _slice(data, data_len)
	if !ok || out_crc == nil {return _fail(.Invalid_Argument, "wotan_plot_crc32_update: data or out_crc is NULL or data_len is negative")}
	out_crc^ = wplot.crc32_update(crc, d)
	return .Ok
}

// The CRC-32 of data (as zlib's crc32)
@(export, link_name = "wotan_plot_crc32_checksum")
wotan_plot_crc32_checksum :: proc "c" (data: [^]u8, data_len: i64, out_crc: ^u32) -> Status {
	context = _context()
	_clear_error()
	d, ok := _slice(data, data_len)
	if !ok || out_crc == nil {return _fail(.Invalid_Argument, "wotan_plot_crc32_checksum: data or out_crc is NULL or data_len is negative")}
	out_crc^ = wplot.crc32_checksum(d)
	return .Ok
}

// data compressed as a zlib stream (RFC 1950), which zlib's uncompress
// reads; at most 2 GB. Free it with wotan_array_u8_free.
@(export, link_name = "wotan_plot_zlib_compress")
wotan_plot_zlib_compress :: proc "c" (data: [^]u8, data_len: i64, out: ^^Array_U8) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_plot_zlib_compress"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	d, ok := _slice(data, data_len)
	if !ok || data_len > i64(max(i32)) {return _fail_in(.Invalid_Argument, fn, "data is NULL, or data_len is negative or larger than 2 GB")}
	return _new_bytes(wplot.zlib_compress(d), out)
}

// The rows of an image (height rows of width x bpp bytes) with PNG's row
// filters: per row the filter's byte and the filtered bytes, the filter
// chosen by the smallest sum of absolute differences. bpp: bytes per pixel,
// 1 .. 8. Compressed with wotan_plot_zlib_compress this is a PNG's IDAT.
@(export, link_name = "wotan_plot_png_filter_rows")
wotan_plot_png_filter_rows :: proc "c" (px: [^]u8, px_len: i64, width, height, bpp: i64, out: ^^Array_U8) -> Status {
	context = _context()
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	_clear_error()
	fn :: "wotan_plot_png_filter_rows"
	if out == nil {return _fail_in(.Invalid_Argument, fn, "out is NULL")}
	out^ = nil
	p, ok := _slice(px, px_len)
	if !ok {return _fail_in(.Invalid_Argument, fn, "px is NULL or px_len is negative")}
	if width < 1 || height < 1 || bpp < 1 || bpp > 8 || i128(width) * i128(height) * i128(bpp) != i128(px_len) {return _fail_in(.Invalid_Argument, fn, "needs width, height >= 1, bpp in 1 .. 8 and width x height x bpp bytes")}
	return _new_bytes(wplot.png_filter_rows(p, int(width), int(height), int(bpp)), out)
}
