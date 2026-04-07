

function should_cluster_this_iter(k::Int, mode::String, cluster_every::Int)
    # always cluster at k=0 to get an initial group map
    if k == 0
        return true
    end

    if mode == "equal"
        # every fixed interval
        return (k % cluster_every == 0)
    elseif mode == "powers"
        # at k = 1, base, base^2, base^3, ...
        return is_power_of(k, cluster_every)
    else
        # fallback: behave like equal spacing
        return (k % cluster_every == 0)
    end
end


function is_power_of(k::Int, base::Int)
    if base <= 1
        return k == 1
    end

    x = 1
    while x < k
        x *= base
    end
    return x == k
end

function compute_effective_groups(
    k::Int,
    K_max::Int,
    W::Int,
    cfg::Dict{String, Any},
)
    mode      = get(cfg, "Mode", "fixed")
    interval  = get(cfg, "DecreasingInterval", 1)
    min_groups = get(cfg, "MinGroups", 1)

    # how many "updates" have happened so far
    level = interval > 0 ? (k ÷ interval) : 0

    K_eff_raw = begin
        if mode == "fixed"
            K_max
        elseif mode == "linear"
            step = get(cfg, "DecreasingStep", 1)
            K_max - level * step
        elseif mode == "divide"
            factor = get(cfg, "Factor", 2)
            factor <= 1 && return max(min_groups, 1)  # avoid divide-by-1 nonsense
            K_max ÷ (factor^level)
        else
            # fallback: behave like fixed
            K_max
        end
    end

    # clip to [min_groups, K_max]
    K_eff = max(min_groups, min(K_eff_raw, K_max))

    # also cannot be larger than number of subproblems W
    return max(1, min(K_eff, W))
end

function write_sp_debug_iteration!(
    case_path::String,
    k::Int,
    subop_sol::Dict;
    prefix::String = "SP_Debug",
    v::Bool = false
)
    # folder: case_path/system/<prefix>/Iteration_k
    base = joinpath(case_path, "system", prefix, "Iteration_$(k)")
    isdir(base) || mkpath(base)

    # determine lambda dimension robustly
    ws = sort(collect(keys(subop_sol)))
    isempty(ws) && return nothing
    w0 = first(ws)
    dim_lambda = length(subop_sol[w0].lambda)

    # iteration-level table
    rows = Vector{NamedTuple}(undef, length(ws))
    for (i, w) in enumerate(ws)
        sol = subop_sol[w]
        nt = (
            w = w,
            theta_coeff = sol.theta_coeff,
            op_cost = sol.op_cost,
            cpu_subop_run = sol.cpu_subop_run,
        )
        # append lambda columns
        λ = sol.lambda
        lambda_nt = NamedTuple{Tuple(Symbol.("lambda_" .* string.(1:dim_lambda)))}(Tuple(λ))
        rows[i] = merge(nt, lambda_nt)
    end

    df = DataFrame(rows)
    CSV.write(joinpath(base, "subproblem_summary.csv"), df)

    if v
        println("Wrote SP debug: ", joinpath(base, "subproblem_summary.csv"))
    end

    return nothing
end

using CSV, DataFrames

function write_lambda_csv!(
    case_path::AbstractString,
    iter::Int,
    subop_sol::Dict,
    linking_variables_sub::Dict
)
    outdir = joinpath(case_path, "benders_debug")
    isdir(outdir) || mkpath(outdir)

    rows = Vector{NamedTuple}()

    for (w, sol) in subop_sol
        lv = linking_variables_sub[w]
        λ  = sol.lambda

        @assert length(lv) == length(λ)

        for i in eachindex(lv)
            push!(rows, (
                iteration = iter,
                w         = w,
                variable  = lv[i],
                lambda    = λ[i],
            ))
        end
    end

    df = DataFrame(rows)

    fname = joinpath(outdir, "lambda_iter_" * lpad(string(iter), 4, '0') * ".csv")

    CSV.write(fname, df)

    return nothing
end

"""
Find the index in linking_vars_ref[w] corresponding to the CO2 budgeting variable.
Uses substring matching on variable *names* (strings stored in linking_vars_ref).
Returns `nothing` if not found.
"""
function find_co2_linking_index(vars_ref::Vector{Tuple{VariableRef,String}},
                                name_contains::Vector{String})
    for (i, (_vref, nm)) in pairs(vars_ref)
        for pat in name_contains
            if occursin(pat, nm)
                return i
            end
        end
    end
    return nothing
end

"""
Extract CO2 dual (π_w) for subproblem w, given linking var refs and lambda vector.
Returns 0.0 if not found (safe default).
"""
function get_co2_dual_for_w(w::Int,
                            linking_vars_ref::Dict{Int, Vector{Tuple{VariableRef,String}}},
                            lambda_vec::Vector{Float64},
                            name_contains::Vector{String})
    vars_ref = linking_vars_ref[w]
    idx = find_co2_linking_index(vars_ref, name_contains)
    if idx === nothing
        return 0.0
    end
    return lambda_vec[idx]
end

function find_co2_lambda_indices(linking_vars_ref::Dict{Int,Vector{Tuple{VariableRef,String}}},
    name_contains::Vector{String})
    w0 = first(keys(linking_vars_ref))
    vars_ref = linking_vars_ref[w0]

    idxs = Int[]
    for (i, (_vref, nm)) in pairs(vars_ref)
        if any(pat -> occursin(pat, nm), name_contains)
        push!(idxs, i)
        end
    end
    sort!(idxs)
    return idxs
end


function build_pi_vec_map(subop_sol::Dict, co2_lambda_idxs::Vector{Int})
    pi_vec_map = Dict{Int,Vector{Float64}}()
    for w in keys(subop_sol)
        λ = subop_sol[w].lambda
        pi_vec_map[w] = [ (i <= length(λ) ? λ[i] : 0.0) for i in co2_lambda_idxs ]
    end
    return pi_vec_map
end


"""
Calibrate plateau values from the FIRST iteration's CO2 duals (pi_map).

Python logic:
- keep nonzero (abs > eps_zero)
- round to ROUND_DECIMALS
- plateau values are those with count >= MIN_REPEAT
- fallback: if none, use the mode (most common) rounded nonzero value
"""
function calibrate_plateau_values_per_index(
    pi_vec_map::Dict{Int,Vector{Float64}};
    ROUND_DECIMALS::Int = 8,
    MIN_REPEAT::Int = 3,
    EPS_ZERO::Float64 = 1e-6
)
    # infer number of CO2 policies (vector length)
    W0 = first(keys(pi_vec_map))
    P  = length(pi_vec_map[W0])

    plateau_per_j = Vector{Vector{Float64}}(undef, P)

    for j in 1:P
        # collect nonzero values for policy j
        nz = Float64[]
        for v in values(pi_vec_map)
            p = v[j]
            if isfinite(p) && abs(p) > EPS_ZERO
                push!(nz, p)
            end
        end

        if isempty(nz)
            plateau_per_j[j] = Float64[]
            continue
        end

        # round
        nzr = round.(nz; digits=ROUND_DECIMALS)

        # counts
        counts = Dict{Float64,Int}()
        for x in nzr
            counts[x] = get(counts, x, 0) + 1
        end

        # candidates with count >= MIN_REPEAT
        plateau = Float64[]
        for (val,cnt) in counts
            if cnt >= MIN_REPEAT
                push!(plateau, val)
            end
        end

        # fallback to mode if none repeats
        if isempty(plateau)
            best_v = first(keys(counts))
            best_c = counts[best_v]
            for (val,cnt) in counts
                if cnt > best_c
                    best_v, best_c = val, cnt
                end
            end
            plateau = [best_v]
        end

        sort!(plateau)
        plateau_per_j[j] = plateau
    end

    return plateau_per_j
end



"""
Classify subproblems into CO2 regimes based on pi values and calibrated plateau.

Returns:
- regime_map :: Dict{Int,Int}   (w => 1 or 2)
- w_regime1  :: Vector{Int}
- w_regime2  :: Vector{Int}
"""
function classify_co2_regimes_multi(
    pi_vec_map::Dict{Int,Vector{Float64}},
    plateau_per_j::Vector{Vector{Float64}};
    EPS_ZERO::Float64 = 1e-6,
    ROUND_DECIMALS::Int = 8
)
    P = length(plateau_per_j)
    plateau_sets = [Set(plateau_per_j[j]) for j in 1:P]

    regime_map = Dict{Int,Int}()

    for (w, vec) in pi_vec_map
        informative = false

        for j in 1:P
            pi = vec[j]
            if !isfinite(pi) || abs(pi) <= EPS_ZERO
                continue
            end
            pir = round(pi; digits=ROUND_DECIMALS)
            if !(pir in plateau_sets[j])
                informative = true
                break
            end
        end

        regime_map[w] = informative ? 2 : 1
    end

    w_regime1 = sort([w for (w,r) in regime_map if r == 1])
    w_regime2 = sort([w for (w,r) in regime_map if r == 2])

    return regime_map, w_regime1, w_regime2
end


function split_K_by_regime(K_eff_s::Int, n1::Int, n2::Int)
    n = n1 + n2
    if n == 0 || K_eff_s == 0
        return 0, 0
    end
    K2 = round(Int, K_eff_s * (n2 / n))
    K2 = clamp(K2, 0, min(n2, K_eff_s))
    K1 = K_eff_s - K2
    K1 = clamp(K1, 0, min(n1, K_eff_s))
    return K1, K2
end

"""
Return a vector of w indices (subset of `candidates`) corresponding to the Top-M
highest score(w) = maximum(abs.(pi_vec_map[w])).
Stable tie-break by w id to keep deterministic ordering.
"""
function select_topM_by_pi(pi_vec_map::Dict{Int,Vector{Float64}},
                           candidates::Vector{Int},
                           M::Int)
    M <= 0 && return Int[]
    isempty(candidates) && return Int[]

    scored = Vector{Tuple{Float64,Int}}(undef, length(candidates))
    @inbounds for (i,w) in enumerate(candidates)
        piv = pi_vec_map[w]
        scored[i] = (maximum(abs.(piv)), w)
    end
    sort!(scored; by = x -> (-x[1], x[2]))  # descending score, then w
    return [scored[i][2] for i in 1:min(M, length(scored))]
end

"""
Coverage + uniqueness check: each original w appears exactly once across groups.
"""
function assert_partition_coverage(period_to_subproblem_map::Dict{Int,Vector{Int}},
                                   adaptive_group_map::Dict{Int,Dict{Int,Vector{Int}}})
    for (s, ws_orig) in period_to_subproblem_map
        ws0 = sort(ws_orig)
        wsG = sort(vcat(values(adaptive_group_map[s])...))
        @assert ws0 == wsG "Coverage mismatch in period $s: original=$(ws0) grouped=$(wsG)"

        # uniqueness: no duplicates
        @assert length(wsG) == length(unique(wsG)) "Duplicate w detected in period $s"
    end
    return nothing
end

function one_group_map(period_map::Dict{Int,Vector{Int}})
    raw = Dict{Int,Dict{Int,Vector{Int}}}()
    for (s, ws) in period_map
        raw[s] = Dict{Int,Vector{Int}}(1 => copy(ws))
    end
    return raw
end

function push_pi_hist!(pi_hist::Dict{Int, Vector{Vector{Float64}}},
                       pi_vec_map::Dict{Int,Vector{Float64}},
                       STAB_L::Int)
    for (w, piv) in pi_vec_map
        buf = get!(pi_hist, w, Vector{Vector{Float64}}())
        push!(buf, copy(piv))
        if length(buf) > STAB_L
            popfirst!(buf)
        end
    end
    return nothing
end

# returns: (unstable_set, stats_dict)
function classify_unstable_by_pi(pi_hist::Dict{Int, Vector{Vector{Float64}}},
                                 pi_vec_map::Dict{Int,Vector{Float64}};
                                 TAU_DPI::Float64,
                                 TAU_VARPI::Float64,
                                 UNSTABLE_MIN_EVENTS::Int)
    unstable = Set{Int}()
    stats = Dict{Int, NamedTuple}()

    for (w, piv_now) in pi_vec_map
        buf = get(pi_hist, w, Vector{Vector{Float64}}())
        T = length(buf)

        if T < 2
            # no delta yet
            stats[w] = (Δπ = 0.0, Varπ = 0.0, T = T)
            continue
        end

        # Δπ between last two recorded events (buf[end-1] -> buf[end])
        piv_prev = buf[end-1]
        d = 0.0
        @inbounds for j in 1:length(piv_now)
            d = max(d, abs(piv_now[j] - piv_prev[j]))
        end

        # Varπ over window (max over j)
        varmax = 0.0
        if T >= UNSTABLE_MIN_EVENTS
            # compute variance per component j
            m = length(piv_now)
            for j in 1:m
                μ = 0.0
                @inbounds for t in 1:T
                    μ += buf[t][j]
                end
                μ /= T
                v = 0.0
                @inbounds for t in 1:T
                    x = buf[t][j] - μ
                    v += x*x
                end
                v /= max(T-1, 1)
                varmax = max(varmax, v)
            end
        end

        stats[w] = (Δπ = d, Varπ = varmax, T = T)

        # unstable rule: big change OR big variance (once enough history)
        if (d >= TAU_DPI) || (T >= UNSTABLE_MIN_EVENTS && varmax >= TAU_VARPI)
            push!(unstable, w)
        end
    end

    return unstable, stats
end

"""
    chunk(ws::Vector{Int}, m::Int) -> Vector{Vector{Int}}

Split a vector `ws` into consecutive blocks of size `m`.
The last block may be smaller.

Example:
    chunk([1,2,3,4,5,6,7], 3)
    => [[1,2,3], [4,5,6], [7]]
"""
function chunk(ws::Vector{Int}, m::Int)
    @assert m >= 1 "chunk size m must be >= 1"
    groups = Vector{Vector{Int}}()
    n = length(ws)
    i = 1
    while i <= n
        push!(groups, ws[i:min(i+m-1, n)])
        i += m
    end
    return groups
end


function benders_cut_slack_explicit(
    m::Model,
    w::Int,
    con::ConstraintRef,
    cut_meta::Dict{ConstraintRef,Dict{Symbol,Any}},
    linking_variables_sub::Dict
)
    θ = m[:vTHETA][w]
    theta_coeff = cut_meta[con][:theta_coeff]
    op_cost     = cut_meta[con][:op_cost]
    λ           = cut_meta[con][:lambda]
    y_add       = cut_meta[con][:y_at_add]
    names       = linking_variables_sub[w]

    @assert length(names) == length(λ)

    rhs = op_cost
    for i in 1:length(names)
        rhs += λ[i] * (JuMP.value(variable_by_name(m, names[i])) - y_add[names[i]])
    end

    return theta_coeff * JuMP.value(θ) - rhs
end

function trim_multi_cut_pool!(
    m::Model,
    linking_variables_sub::Dict;
    k::Int,
    keep_per_w::Int = 8,         # hard floor
    keep_frac::Float64 = 0.20,   # keep ceil(keep_frac * n_w) per w
    min_age::Int = 3,
    eps_bind::Float64 = 1e-5,
    v::Bool = false
)
    cut_refs = m.ext[:BendersCutRefs]
    cut_meta = m.ext[:BendersCutMeta]

    # -------------------------
    # PASS 1: compute slacks + choose keep sets for ALL w
    # (NO deletes, NO model modifications)
    # -------------------------
    keep_by_w = Dict{Int, Set{ConstraintRef}}()
    slacks_by_con = Dict{ConstraintRef, Float64}()  # optional: for logging

    for w in sort(collect(keys(cut_refs)))
        refs = cut_refs[w]
        isempty(refs) && continue

        slack_list = Tuple{ConstraintRef, Float64}[]
        for con in refs
            JuMP.is_valid(m, con) || continue
            haskey(cut_meta, con) || continue

            s = benders_cut_slack_explicit(m, w, con, cut_meta, linking_variables_sub)
            s = max(s, 0.0)

            # store for later (no need to query after deletes)
            slacks_by_con[con] = s
            cut_meta[con][:last_slack] = s

            push!(slack_list, (con, s))
        end
        isempty(slack_list) && continue

        sort!(slack_list, by = x -> x[2])  # smallest slack = most relevant

        n_w = length(slack_list)
        keep_target = max(keep_per_w, ceil(Int, keep_frac * n_w))

        keep = Set{ConstraintRef}()

        # (A) keep all binding-ish cuts
        for (con, s) in slack_list
            if s <= eps_bind
                push!(keep, con)
            else
                break
            end
        end

        # (B) keep top keep_target by slack
        for i in 1:min(keep_target, n_w)
            push!(keep, slack_list[i][1])
        end

        # (C) always keep newest by iter_added
        newest = slack_list[end][1]
        newest_iter = -typemax(Int)
        for con in refs
            if haskey(cut_meta, con)
                it = get(cut_meta[con], :iter_added, -typemax(Int))
                if it > newest_iter
                    newest_iter = it
                    newest = con
                end
            end
        end
        push!(keep, newest)

        keep_by_w[w] = keep
    end

    # -------------------------
    # PASS 2: delete cuts (NO JuMP.value/dual calls here)
    # -------------------------
    deleted = 0

    for w in sort(collect(keys(cut_refs)))
        refs = cut_refs[w]
        isempty(refs) && continue

        keep = get(keep_by_w, w, Set{ConstraintRef}())
        new_refs = ConstraintRef[]

        for con in refs
            # purge invalid refs
            if !JuMP.is_valid(m, con)
                if haskey(cut_meta, con); delete!(cut_meta, con); end
                continue
            end
            # if missing meta, keep it (don’t crash)
            if !haskey(cut_meta, con)
                push!(new_refs, con)
                continue
            end

            # keep set
            if con in keep
                push!(new_refs, con)
                continue
            end

            # protected cuts
            if get(cut_meta[con], :protected, false)
                push!(new_refs, con)
                continue
            end

            # age protection
            it_added = get(cut_meta[con], :iter_added, k)
            if (k - it_added) < min_age
                push!(new_refs, con)
                continue
            end

            if v
                s = get(slacks_by_con, con, get(cut_meta[con], :last_slack, NaN))
                @info("[CutTrimDelete] w=$w iter_added=$(get(cut_meta[con], :iter_added, -1)) slack=$s")
            end

            JuMP.delete(m, con)
            deleted += 1
            delete!(cut_meta, con)
        end

        cut_refs[w] = new_refs
    end

    return deleted
end












