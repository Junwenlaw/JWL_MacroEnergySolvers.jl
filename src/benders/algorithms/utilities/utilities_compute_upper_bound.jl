
function compute_upper_bound_multi_cuts(m::Model,planning_sol::NamedTuple,subop_sol::Dict)
	
	any(subop_sol[w].theta_coeff==0 for w in keys(subop_sol)) && return Inf;

	point = Dict(m[:vTHETA][w] => subop_sol[w].op_cost for w in keys(subop_sol));

	UB = planning_sol.fixed_cost + value(x -> point[x], m[:eApproximateVariableCost])
	
	return UB
end

function compute_upper_bound_single_cut(m::Model,planning_sol::NamedTuple,subop_sol::Dict,period_to_subproblem_map::Dict)

    any(subop_sol[w].theta_coeff == 0 for w in keys(subop_sol)) && return Inf

	point = Dict(m[:vTHETA][s] => sum(subop_sol[w].op_cost for w in period_to_subproblem_map[s]) for s in keys(period_to_subproblem_map))
	
	UB = planning_sol.fixed_cost + value(x -> point[x], m[:eApproximateVariableCost])

    return UB
end

function compute_upper_bound_group_cuts(
    m::Model,
    planning_sol::NamedTuple,
    subop_sol::Dict,
    group_map::Dict{Int, Dict{Int, Vector{Int}}}
)
    # if any subproblem is infeasible, UB is infinite
    any(subop_sol[w].theta_coeff == 0 for w in keys(subop_sol)) && return Inf

    point = Dict(
        m[:vTHETA][s, g] =>
            sum((subop_sol[w].op_cost for w in group_map[s][g]); init = 0.0)
        for s in keys(group_map)
        for g in keys(group_map[s])
    )

    UB = planning_sol.fixed_cost + value(x -> point[x], m[:eApproximateVariableCost])

    return UB
end

function compute_upper_bound_group_cuts_disaggregated(m::Model, planning_sol::NamedTuple, subop_sol::Dict)
	# With per-subproblem θ_w variables, UB evaluation substitutes each θ_w individually
	any(subop_sol[w].theta_coeff == 0 for w in keys(subop_sol)) && return Inf

	point = Dict(m[:vTHETA][w] => subop_sol[w].op_cost for w in keys(subop_sol))

	UB = planning_sol.fixed_cost + value(x -> point[x], m[:eApproximateVariableCost])

	return UB
end
