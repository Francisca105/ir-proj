
#include <rrt_planner/rrt_planner.h>

namespace rrt_planner {

    RRTPlanner::RRTPlanner(costmap_2d::Costmap2DROS *costmap, 
            const rrt_params& params) : params_(params), collision_dect_(costmap) {

        costmap_ = costmap->getCostmap();
        map_width_  = costmap_->getSizeInMetersX();
        map_height_ = costmap_->getSizeInMetersY();

        // Default pgm size is too large so we hardcode sampling bounds for the lab map
//        random_double_x.setRange(-map_width_, map_width_);
//        random_double_y.setRange(-map_height_, map_height_);
        random_double_x.setRange(-5, 7);
        random_double_y.setRange(-3, 7);

        random_double_prob.setRange(0.0, 1.0);

        nodes_.reserve(params_.max_num_nodes);
    }

    bool RRTPlanner::planPath() {

        // clear everything before planning
        nodes_.clear();

        // Start Node
        createNewNode(start_, -1);

        double *p_rand, *p_new;
        Node nearest_node;

        for (unsigned int k = 1; k <= params_.max_num_nodes; k++) {

            p_rand = sampleRandomPoint();
            nearest_node = nodes_[getNearestNodeId(p_rand)];
            p_new = extendTree(nearest_node.pos, p_rand); // new point and node candidate

            if (!collision_dect_.obstacleBetween(nearest_node.pos, p_new)) {
                createNewNode(p_new, nearest_node.node_id);

            } else {
                continue;
            }

            if(k > params_.min_num_nodes) {
                
                if(computeDistance(p_new, goal_) <= params_.goal_tolerance){
                    return true;
                }
            }
        }

        return false;
    }

    int RRTPlanner::getNearestNodeId(const double *point) {

        int nearest_node_id = -1;
        double min_dist = DBL_MAX; // Initialize with the largest possible double value

        // Iterate through all existing nodes to find the closest one
        for (size_t i = 0; i < nodes_.size(); ++i) {
            double dist = computeDistance(nodes_[i].pos, point);
            if (dist < min_dist) {
                min_dist = dist;
                nearest_node_id = nodes_[i].node_id;
            }
        }
        return nearest_node_id;

    }

    void RRTPlanner::createNewNode(const double* pos, int parent_node_id) {

        Node new_node;

        new_node.pos[0] = pos[0];
        new_node.pos[1] = pos[1];
        new_node.parent_id = parent_node_id;
        new_node.node_id = nodes_.size(); // The new ID is the current size of the vector

        nodes_.emplace_back(new_node);
        
    }

    double* RRTPlanner::sampleRandomPoint() {

        // Generate random x and y coordinates within the map's range
        rand_point_[0] = random_double_x.generate();
        rand_point_[1] = random_double_y.generate();

        return rand_point_;
    }

    double* RRTPlanner::getBiasedSample() {
        double prob = random_double_prob.generate();

        if (prob < params_.goal_bias) {
            // With probability 'goal_bias', sample the goal
            return goal_;
        } else {
            // Otherwise, sample a random point
            rand_point_[0] = random_double_x.generate();
            rand_point_[1] = random_double_y.generate();
            return rand_point_;
        }
}

    double* RRTPlanner::extendTree(const double* point_nearest, const double* point_rand) {

        // Calculate the vector from the nearest node to the random point
        double dx = point_rand[0] - point_nearest[0];
        double dy = point_rand[1] - point_nearest[1];
        double dist = std::hypot(dx, dy); // Equivalent to computeDistance

        // If the random point is closer than the step size, just use the random point
        if (dist < params_.step) {
            candidate_point_[0] = point_rand[0];
            candidate_point_[1] = point_rand[1];
        } else {
            // Otherwise, create a new point by moving 'step' distance along the vector
            candidate_point_[0] = point_nearest[0] + (dx / dist) * params_.step;
            candidate_point_[1] = point_nearest[1] + (dy / dist) * params_.step;
        }

        return candidate_point_;
    }

    const std::vector<Node>& RRTPlanner::getTree() {

        return nodes_;
    }

    void RRTPlanner::setStart(double *start) {

        start_[0] = start[0];
        start_[1] = start[1];
    }

    void RRTPlanner::setGoal(double *goal) {

        goal_[0] = goal[0];
        goal_[1] = goal[1];
    }

};