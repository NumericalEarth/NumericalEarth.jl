#####
##### Changes to ConservativeRegridding's Oceananigans extension, to move upstream
#####

using ConservativeRegridding: ConservativeRegridding
using Oceananigans.Fields: AbstractField, Field

const Trees       = ConservativeRegridding.Trees
const GOCore      = ConservativeRegridding.GOCore
const GI          = ConservativeRegridding.GeoInterface
const GeometryOps = ConservativeRegridding.GeometryOps

oceananigans_extension() = Base.get_extension(ConservativeRegridding, :ConservativeRegriddingOceananigansExt)

# TODO: upstream reads and writes the interior of a field; a regridder that covers the halos reads and writes them too.
function ConservativeRegridding.initialize_regridding!(regridder, field::Field, source::AbstractVector; kwargs...)
    length(source) == length(parent(field)) ||
        return invoke(ConservativeRegridding.initialize_regridding!, Tuple{Any, AbstractField, AbstractVector}, regridder, field, source; kwargs...)
    copyto!(source, vec(parent(field)))
    return regridder
end

function ConservativeRegridding.finalize_regridding!(field::Field, regridder, destination::AbstractVector; normalize = true, kwargs...)
    length(destination) == length(parent(field)) ||
        return invoke(ConservativeRegridding.finalize_regridding!, Tuple{AbstractField, Any, AbstractVector}, field, regridder, destination;
                      normalize, kwargs...)
    normalize && (destination ./= regridder.dst_areas)
    copyto!(vec(parent(field)), destination)
    return field
end
