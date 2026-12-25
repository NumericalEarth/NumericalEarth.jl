# File-name pieces shared by the Copernicus Marine datasets

start_date_str(date) = string(date)
end_date_str(date) = string(date)
start_date_str(dates::AbstractVector) = first(dates) |> string
end_date_str(dates::AbstractVector) = last(dates) |> string

bbox_strs(::Nothing) = "_nothing", "_nothing"
bbox_strs(c::Number) = @sprintf("_%.1f", c), @sprintf("_%.1f", c)

function bbox_strs(c)
    first = @sprintf("_%.1f", c[1])
    second = @sprintf("_%.1f", c[2])
    return first, second
end

colon2dash(s::String) = replace(s, ":" => "-")

function region_suffix(::Nothing)
    return ""
end

function region_suffix(region)
    w, e = bbox_strs(region.longitude)
    s, n = bbox_strs(region.latitude)
    return string(w, e, s, n, z_suffix(region.z))
end

# A z-restricted download must cache to a distinct file from the full-column one,
# otherwise `skip_existing` returns the wrong (full-depth) file. Regions without
# `z` keep their existing filenames (empty suffix) for backward compatibility.
z_suffix(::Nothing) = ""
z_suffix(z) = string(bbox_strs(z)...)
