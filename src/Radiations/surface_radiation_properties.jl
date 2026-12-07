struct SurfaceRadiationProperties{A, E}
    albedo :: A
    emissivity :: E

    function SurfaceRadiationProperties(albedo, emissivity)
        albedo = space_time_function(albedo)
        emissivity = space_time_function(emissivity)
        return new{typeof(albedo), typeof(emissivity)}(albedo, emissivity)
    end
end

"""
    SurfaceRadiationProperties(albedo, emissivity)

Bundle the radiative properties of a single surface (ocean, sea ice, snow, land)
that participate in radiative flux computation: shortwave reflectivity (`albedo`)
and longwave emissivity (`emissivity`).

`albedo` may be a `Number`, a `LatitudeDependentAlbedo`, a `TabulatedAlbedo`, a function
of `(λ, φ, z, t)`, or any other object for which `Oceananigans.Utils.getvalue` is defined.
`emissivity` may be any of these except the albedo types.
"""
SurfaceRadiationProperties(; albedo, emissivity = default_water_emissivity) =
    SurfaceRadiationProperties(albedo, emissivity)

Adapt.adapt_structure(to, s::SurfaceRadiationProperties) =
    SurfaceRadiationProperties(Adapt.adapt(to, s.albedo),
                               Adapt.adapt(to, s.emissivity))

Base.summary(::SurfaceRadiationProperties) = "SurfaceRadiationProperties"

function Base.show(io::IO, s::SurfaceRadiationProperties)
    print(io, summary(s), ":", '\n')
    print(io, "├── albedo: ",     prettysummary(s.albedo), '\n')
    print(io, "└── emissivity: ", prettysummary(s.emissivity))
end
