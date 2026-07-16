# Changelog

## 0.1.1

### Fixed
- Multi-component inequality blocks no longer report a dual from a
  component-magnitude consensus heuristic. A block dual is now returned only
  when sound: forwarded for single-row blocks, 0.0 when every component is
  inactive, otherwise withheld as NaN (see `dual_details` for components).

### Performance
- Dual reporting no longer rescans all constraint blocks per row; block
  lookups are now indexed once per call.
