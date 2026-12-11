struct SurfaceRadiationProperties{A, E}
    albedo :: A
    emissivity :: E
end

"""
    SurfaceRadiationProperties(albedo, emissivity)

Bundle the radiative properties of a single surface (ocean, sea ice, snow, land)
that participate in radiative flux computation: shortwave reflectivity (`albedo`)
and longwave emissivity (`emissivity`).

`albedo` may be a `Number`, a `Field`, a `LatitudeDependentAlbedo`, a `TabulatedAlbedo` or a `SeaIceAlbedo`;
`emissivity` a `Number` or a `Field`.
"""
SurfaceRadiationProperties(; albedo, emissivity = default_water_emissivity) =
    SurfaceRadiationProperties(albedo, emissivity)

Adapt.adapt_structure(to, s::SurfaceRadiationProperties) =
    SurfaceRadiationProperties(Adapt.adapt(to, s.albedo),
                               Adapt.adapt(to, s.emissivity))

# A `Field` takes its value at the cell; a number or an albedo model is itself.
@inline InterfaceComputations.local_interface_formulation(s::SurfaceRadiationProperties, i, j, grid, time) =
    SurfaceRadiationProperties(state2dindex(s.albedo, i, j, grid, time), state2dindex(s.emissivity, i, j, grid, time))

Base.summary(::SurfaceRadiationProperties) = "SurfaceRadiationProperties"

function Base.show(io::IO, s::SurfaceRadiationProperties)
    print(io, summary(s), ":", '\n')
    print(io, "├── albedo: ",     prettysummary(s.albedo), '\n')
    print(io, "└── emissivity: ", prettysummary(s.emissivity))
end
