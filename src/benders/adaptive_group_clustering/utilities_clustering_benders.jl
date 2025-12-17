function extract_dispatch_timeseries_for_asset(
    dispatch_df::DataFrame,
    commodity::AbstractString,
    asset_type::AbstractString,
    reshape_wide_func
)
    isempty(dispatch_df) && return DataFrame()

    # Convert config strings → Symbols to match DataFrame
    commodity_sym  = Symbol(commodity)
    asset_type_sym = Symbol(asset_type)

    df = dispatch_df[
        (dispatch_df.commodity .== commodity_sym) .&
        (dispatch_df.type .== asset_type_sym),
        :
    ]

    isempty(df) && return DataFrame()

    try
        return reshape_wide_func(df, :time, :component_id, :value)
    catch err
        @error "reshape_wide failed for commodity=$commodity asset_type=$asset_type"
        @error err
        return DataFrame()
    end
end

function build_group_map_from_period_map(PeriodMap::DataFrame)
    local_map = Dict{Int, Vector{Int}}()

    for row in eachrow(PeriodMap)
        rep = row.Rep_Period_Index      # representative subproblem ID (global w)
        idx = row.Period_Index    # member subproblem ID

        if !haskey(local_map, rep)
            local_map[rep] = Int[]
        end
        push!(local_map[rep], idx)
    end

    # Sort members for determinism
    for v in values(local_map)
        sort!(v)
    end

    return local_map
end


function print_group_map(group_map::Dict{Int, Dict{Int, Vector{Int}}})
    println("\n========== Global Group Map Summary ==========")

    if isempty(group_map)
        println("(Group map is empty.)")
        return
    end

    for period in sort(collect(keys(group_map)))
        println("\nPeriod $period:")
        local_map = group_map[period]

        if isempty(local_map)
            println("  (No groups found)")
            continue
        end

        for rep in sort(collect(keys(local_map)))
            members = sort(local_map[rep])
            println("  Group $rep → Members: $(members)")
        end
    end

    println("\n========== End Global Group Map ==========\n")
end


function to_string_keys(x)
    if x isa Dict
        return Dict(string(k) => to_string_keys(v) for (k,v) in x)
    elseif x isa Vector
        return [to_string_keys(v) for v in x]
    elseif x isa JSON3.Object
        return Dict(string(k) => to_string_keys(v) for (k,v) in pairs(x))
    else
        return x
    end
end