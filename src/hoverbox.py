"""Fixed hover info box for the folium map (replaces mouse-following tooltips).

Adds a panel in the map's top-right corner that shows the hovered area's name and value,
and removes the browser's focus rectangle that appears around a clicked shape.
"""

from branca.element import MacroElement
from jinja2 import Template

CSS = """
.hover-info {background: rgba(255,255,255,0.95); padding: 10px 14px; border-radius: 8px;
  box-shadow: 0 1px 6px rgba(0,0,0,0.25); font: 14px/1.4 'Segoe UI', Inter, sans-serif;
  min-width: 220px; max-width: 320px; color: #1f2328;}
.hover-info .hi-name {font-weight: 600; font-size: 15px; margin-bottom: 4px;}
.hover-info .hi-label {color: #666; font-size: 12px;}
.hover-info .hi-val {font-size: 20px; font-weight: 700; color: #1f4e9c;}
.hover-info .hi-hint {color: #666; font-size: 13px;}
.hover-info .hi-sub {color: #444; font-size: 13px; margin-top: 4px;}
.leaflet-interactive:focus, path.leaflet-interactive:focus {outline: none !important;}
.leaflet-container :focus {outline: none !important;}
"""


class HoverInfo(MacroElement):
    """Add LAST (after the GeoJson layers) so their shapes exist when the script runs."""

    _template = Template("""
    {% macro script(this, kwargs) %}
    (function() {
      var map = {{ this._parent.get_name() }};
      var style = document.createElement('style');
      style.innerHTML = {{ this.css|tojson }};
      document.head.appendChild(style);

      var box = L.control({position: 'topright'});
      box.onAdd = function() {
        this._div = L.DomUtil.create('div', 'hover-info');
        L.DomEvent.disableClickPropagation(this._div);
        this.update();
        return this._div;
      };
      box.update = function(p) {
        if (!p) { this._div.innerHTML = '<span class="hi-hint">' + {{ this.hint|tojson }} + '</span>'; return; }
        var label = p.kind === 'context' ? '' : {{ this.label|tojson }};
        this._div.innerHTML = '<div class="hi-name">' + p.name + '</div>' +
          (label ? '<div class="hi-label">' + label + '</div>' : '') +
          '<div class="hi-val"' + (p.kind === 'context' ? ' style="font-size:13px;color:#444;font-weight:500"' : '') +
          '>' + p.value + '</div>' +
          (p.hh !== undefined ? '<div class="hi-sub">' + p.hh + ' households · ' + p.ppl + ' people</div>' : '');
      };
      box.addTo(map);

      function bind(layer) {
        var p = layer.feature && layer.feature.properties;
        if (!p || !p.kind || p.kind === 'outline') { return; }
        layer.on('mouseover', function() { box.update(p); });
      }
      map.eachLayer(function(l) {
        if (l.eachLayer) { l.eachLayer(bind); } else { bind(l); }
      });
    })();
    {% endmacro %}
    """)

    def __init__(self, label, hint="Hover over an area to see its value"):
        super().__init__()
        self._name = "HoverInfo"
        self.label = label
        self.hint = hint
        self.css = CSS
