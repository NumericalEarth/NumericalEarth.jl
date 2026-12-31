struct XDirection end
struct YDirection end

struct BarotropicPotentialForcing{D, P}
    direction :: D
    potential :: P
end

Adapt.adapt_structure(to, bpf::BarotropicPotentialForcing) =
    BarotropicPotentialForcing(adapt(to, bpf.direction),
                               adapt(to, bpf.potential))

const XDirectionBPF = BarotropicPotentialForcing{<:XDirection}
const YDirectionBPF = BarotropicPotentialForcing{<:YDirection}

@inline (bpf::XDirectionBPF)(i, j, k, grid, clock, fields) = - ∂xᶠᶜᶜ(i, j, k, grid, bpf.potential)
@inline (bpf::YDirectionBPF)(i, j, k, grid, clock, fields) = - ∂yᶜᶠᶜ(i, j, k, grid, bpf.potential)

forcing_barotropic_potential(something) = nothing
forcing_barotropic_potential(f::BarotropicPotentialForcing) = f.potential.data
function forcing_barotropic_potential(mro::MultiRegionObject)
    potentials = map(forcing_barotropic_potential, mro.regional_objects)
    return all(isnothing, potentials) ? nothing : MultiRegionObject(potentials)
end

function forcing_barotropic_potential(mf::MultipleForcings)
    n = findfirst(f -> f isa BarotropicPotentialForcing, mf.forcings)
    if isnothing(n)
        return nothing
    else
        return forcing_barotropic_potential(mf.forcings[n])
    end
end

forcing_barotropic_potential(sim::Simulation) = forcing_barotropic_potential(sim.model)

function forcing_barotropic_potential(model::HydrostaticFreeSurfaceModel)
    u_potential = forcing_barotropic_potential(model.forcing.u)
    v_potential = forcing_barotropic_potential(model.forcing.v)
    if u_potential isa MultiRegionObject && v_potential isa MultiRegionObject
        @assert all(u === v for (u, v) in zip(u_potential.regional_objects, v_potential.regional_objects))
    else
        @assert u_potential === v_potential
    end
    return u_potential
end
